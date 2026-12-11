"""Vérification PISTE : comparaison des textes et client HTTP, sans réseau (MockTransport)."""

import json

import httpx

from lra.verify.piste import PisteClient, Report, compare, ms_to_date, normalize, run

LOCAL = {
    "id": "LEGIARTI000037703232",
    "num": "L1",
    "etat": "VIGUEUR",
    "text": "Les acheteurs et les autorités concédantes choisissent librement\nleurs moyens.",
}
# 1er avril 2019 à minuit, heure de Paris, en millisecondes : la veille à 22 h en UTC.
DEBUT_MS = 1554069600000
OPEN_END_MS = 32472144000000  # 1er janvier 2999


def article(**overrides):
    base = {
        "id": LOCAL["id"],
        "num": "L1",
        "etat": "VIGUEUR",
        "texte": "Les acheteurs et les autorités concédantes  choisissent librement leurs moyens.",
        "dateDebut": DEBUT_MS,
        "dateFin": OPEN_END_MS,
    }
    return {**base, **overrides}


def test_normalize_ignores_layout():
    assert normalize("a  b\n\nc ") == "a b c"


def test_ms_to_date_keeps_paris_day():
    assert ms_to_date(DEBUT_MS) == "2019-04-01"
    assert ms_to_date(OPEN_END_MS) == "2999-01-01"
    assert ms_to_date(None) is None


def test_identical_text_in_force():
    c = compare(LOCAL, article())
    assert c.status == "identique" and c.similarity == 1.0
    assert c.num_ok and c.modified_since_snapshot is False


def test_html_only_and_small_difference():
    html = "<p>Les acheteurs et les autorités concédantes choisissent librement leurs moyens</p>"
    c = compare(LOCAL, article(texte=None, texteHtml=html))
    assert c.status == "quasi_identique"


def test_modified_since_snapshot():
    c = compare(LOCAL, article(etat="MODIFIE", dateFin=1798761600000, texte="Tout autre texte."))
    assert c.status == "different" and c.modified_since_snapshot is True
    assert c.etat_api == "MODIFIE" and c.date_fin_api == "2027-01-01"


def mock_client(calls, article_status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/api/oauth/token":
            form = dict(x.split("=") for x in request.content.decode().split("&"))
            assert form["grant_type"] == "client_credentials" and form["scope"] == "openid"
            return httpx.Response(200, json={"access_token": f"tok{len(calls)}", "expires_in": 3600})
        assert request.url.path == "/dila/legifrance/lf-engine-app/consult/getArticle"
        assert json.loads(request.content) == {"id": LOCAL["id"]}
        if article_status == 401 and request.headers["Authorization"] == "Bearer tok1":
            return httpx.Response(401)
        if article_status == 404:
            return httpx.Response(404)
        return httpx.Response(200, json={"article": article()})

    return PisteClient("id", "secret", transport=httpx.MockTransport(handler), min_interval=0)


def test_client_fetches_with_bearer_token():
    calls = []
    checks = run(mock_client(calls), [LOCAL])
    assert [c.status for c in checks] == ["identique"]
    assert calls[1].headers["Authorization"] == "Bearer tok1"


def test_client_refreshes_expired_token():
    calls = []
    checks = run(mock_client(calls, article_status=401), [LOCAL])
    assert [c.status for c in checks] == ["identique"]
    assert [r.url.path.rsplit("/", 1)[-1] for r in calls] == ["token", "getArticle", "token", "getArticle"]


def test_missing_article_and_bad_credentials():
    assert run(mock_client([], article_status=404), [LOCAL])[0].status == "introuvable"

    refused = PisteClient("id", "bad", transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    check = run(refused, [LOCAL])[0]
    assert check.status == "erreur" and check.detail == "RuntimeError"


def test_forbidden_reports_http_status():
    def handler(request):
        if request.url.path == "/api/oauth/token":
            return httpx.Response(200, json={"access_token": "t"})
        return httpx.Response(403)

    client = PisteClient("id", "secret", transport=httpx.MockTransport(handler), min_interval=0)
    check = run(client, [LOCAL])[0]
    assert check.status == "erreur" and check.detail == "HTTP 403"


def test_report_summary_and_markdown():
    report = Report("2026-11-08", "production", 1, "abc")
    report.checks = [compare(LOCAL, article()), compare(LOCAL, article(etat="ABROGE", texte="x"))]
    s = report.summary()
    assert s["statuts"] == {"identique": 1, "different": 1}
    assert s["modifies_depuis_instantane"] == 1
    md = report.to_markdown()
    assert "| different | 1 |" in md and "ABROGE" in md
    assert "secret" not in md


def test_sample_only_applicable_articles(tmp_path):
    import os
    import shutil
    from pathlib import Path

    import pytest

    url = os.environ.get("LRA_TEST_DATABASE_URL")
    if not url:
        pytest.skip("LRA_TEST_DATABASE_URL non défini")
    import psycopg

    from lra.db.load import load_corpus
    from lra.ingest.build import build_corpus
    from lra.verify.piste import sample_articles

    fixtures = Path(__file__).parent / "fixtures"
    articles = tmp_path / "ccp" / "articles"
    articles.mkdir(parents=True)
    for name in ("LEGIARTI000037703232.xml", "SYNTHETIC_modifie.xml"):
        shutil.copy(fixtures / name, articles / name)
    build_corpus(tmp_path / "ccp", tmp_path / "corpus", "Freemium_legi_global_20261108-140000.tar.gz", None)
    with psycopg.connect(url) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS feedback, query_log, article_embedding, article_version, corpus_meta CASCADE"
        )
        conn.commit()
        load_corpus(conn, tmp_path / "corpus")
        sample = sample_articles(conn, "2026-11-08", 10, seed=1)
    assert [a["num"] for a in sample] == ["L1"]
    assert sample[0]["id"] == "LEGIARTI000037703232"
