"""API FastAPI : validation, coût, journal, retours et indicateurs.

Les tests de bout en bout utilisent la base jetable (LRA_TEST_DATABASE_URL) avec un encodeur,
un reranker et un LLM factices : pas de torch, pas d'Ollama.
"""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from lra.api.app import create_app
from lra.api.pipeline import Pipeline, Settings, estimate_cost, legifrance_url
from lra.generation.llm import LLMResult
from lra.ingest.build import build_corpus
from test_vector import FakeEncoder

FIXTURES = Path(__file__).parent / "fixtures"
TEST_URL = os.environ.get("LRA_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not TEST_URL, reason="LRA_TEST_DATABASE_URL non défini")


class FakeScorer:
    """Score = nombre de mots de la question présents dans le document."""

    def score(self, query, documents):
        words = set(query.lower().split())
        return [float(len(words & set(d.lower().split()))) - 2.0 for d in documents]


class FakeLLM:
    name = "fake-llm"

    def __init__(self, payload=None, error=None):
        self.payload = payload or {"refus": False, "reponse": "Oui.", "citations": ["L1"], "motif_refus": ""}
        self.error = error

    def chat(self, system, user, schema):
        if self.error:
            raise self.error
        return LLMResult(json.dumps(self.payload), self.name, 42.0, 300, 20)


def fake_pipeline(llm=None, **settings):
    return Pipeline(
        settings=Settings(embedding_config="fake", **settings),
        encoder=FakeEncoder(),
        scorer=FakeScorer(),
        llm=llm or FakeLLM(),
    )


# --- Sans base -------------------------------------------------------------------------------


def test_legifrance_url():
    assert legifrance_url("LEGIARTI000037703232") == (
        "https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000037703232"
    )


def test_cost_is_zero_for_local_and_unknown_without_prices():
    assert estimate_cost(Settings(llm="ministral-3:3b"), 1000, 100) == 0.0
    assert estimate_cost(Settings(llm="groq:qwen/qwen3.8-27b"), 1000, 100) is None
    priced = Settings(llm="groq:m", price_input_per_mtok=0.5, price_output_per_mtok=2.0)
    assert estimate_cost(priced, 1_000_000, 500_000) == pytest.approx(1.5)
    assert estimate_cost(priced, None, 10) is None


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("LRA_LLM", "groq:qwen/qwen3.8-27b")
    monkeypatch.setenv("LRA_REFUSAL_THRESHOLD", "0.1")
    monkeypatch.delenv("LRA_PRICE_INPUT_PER_MTOK", raising=False)
    s = Settings.from_env()
    assert s.llm == "groq:qwen/qwen3.8-27b" and s.hosted
    assert s.threshold == 0.1 and s.price_input_per_mtok is None


def test_empty_env_values_mean_default(monkeypatch):
    monkeypatch.setenv("LRA_LLM", "")
    monkeypatch.setenv("LRA_REFUSAL_THRESHOLD", "")
    s = Settings.from_env()
    assert s.llm == "ministral-3:3b" and s.threshold is None


@pytest.fixture
def offline_client():
    app = create_app(fake_pipeline(), connect=lambda: MagicMock())
    return TestClient(app)


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/ask", {"question": "?"}),
        ("/ask", {"question": "Une question valide ?", "as_of": "pas-une-date"}),
        ("/search", {"query": "accord-cadre", "k": 0}),
        ("/search", {"query": "accord-cadre", "k": 31}),
        ("/feedback", {"query_id": "pas-un-uuid", "rating": "up"}),
        ("/feedback", {"query_id": "00000000-0000-0000-0000-000000000000", "rating": "bof"}),
    ],
)
def test_invalid_requests_are_rejected(offline_client, path, body):
    assert offline_client.post(path, json=body).status_code == 422


def test_index_serves_web_page(offline_client):
    r = offline_client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    page = r.text
    assert "LexCommande" in page and "pas un conseil juridique" in page
    for route in ("/health", "/ask", "/feedback"):
        assert f'"{route}"' in page
    assert "innerHTML" not in page  # textes du modèle et de l'utilisateur insérés en texte, jamais en HTML


def test_health_reports_unreachable_db():
    import psycopg

    def broken():
        raise psycopg.OperationalError("connexion refusée")

    with TestClient(create_app(fake_pipeline(), connect=broken)) as client:
        r = client.get("/health")
    assert r.status_code == 503
    assert client.post("/ask", json={"question": "Une question ?"}).status_code == 503


# --- Avec base -------------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    psycopg = pytest.importorskip("psycopg")
    from lra.db.load import load_corpus
    from lra.embeddings.index import index_articles

    articles = tmp_path / "ccp" / "articles"
    articles.mkdir(parents=True)
    for name in ("LEGIARTI000037703232.xml", "SYNTHETIC_modifie.xml"):
        shutil.copy(FIXTURES / name, articles / name)
    build_corpus(tmp_path / "ccp", tmp_path / "corpus", "Freemium_legi_global_20261108-140000.tar.gz", None)
    with psycopg.connect(TEST_URL) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS feedback, query_log, article_embedding, article_version, corpus_meta CASCADE"
        )
        conn.commit()
        load_corpus(conn, tmp_path / "corpus")
        index_articles(conn, FakeEncoder())
    return lambda: psycopg.connect(TEST_URL)


@needs_db
def test_health(db):
    with TestClient(create_app(fake_pipeline(), connect=db)) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["corpus_date"] == "2026-11-08"
    assert body["models_loaded"] is True


@needs_db
def test_search_returns_applicable_articles_with_links(db):
    with TestClient(create_app(fake_pipeline(), connect=db)) as client:
        body = client.post("/search", json={"query": "acheteurs propres moyens"}).json()
        old = client.post("/search", json={"query": "premier point", "as_of": "2025-01-01", "k": 1}).json()
    assert [a["num"] for a in body["results"]] == ["L1"]
    assert body["results"][0]["url"].endswith("/LEGIARTI000037703232")
    assert body["as_of"] == "2026-11-08"
    assert [a["num"] for a in old["results"]] == ["L9999-1"]


@needs_db
def test_ask_feedback_and_stats(db):
    with TestClient(create_app(fake_pipeline(), connect=db)) as client:
        r = client.post(
            "/ask", json={"question": "Les acheteurs peuvent-ils utiliser leurs propres moyens ?"}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["refused"] is False and body["answer"] == "Oui."
        assert body["citations"][0]["num"] == "L1"
        assert body["citations"][0]["url"].startswith("https://www.legifrance.gouv.fr/codes/article_lc/")
        assert body["cost_usd"] == 0.0 and body["llm_ms"] == 42.0
        assert "pas un conseil juridique" in body["disclaimer"]

        assert (
            client.post("/feedback", json={"query_id": body["query_id"], "rating": "up"}).status_code == 201
        )
        unknown = {"query_id": "00000000-0000-0000-0000-000000000000", "rating": "down"}
        assert client.post("/feedback", json=unknown).status_code == 404

        stats = client.get("/stats").json()
    assert stats["questions"] == 1 and stats["taux_refus"] == 0.0
    assert stats["retours_utiles"] == 1 and stats["retours_pas_utiles"] == 0
    assert stats["cout_total_usd"] == 0.0 and stats["questions_cout_inconnu"] == 0

    with db() as conn:
        row = conn.execute("SELECT model, refused, citations, prompt_tokens FROM query_log").fetchone()
    assert row == ("fake-llm", False, ["L1"], 300)


@needs_db
def test_refusal_is_logged(db):
    llm = FakeLLM({"refus": True, "reponse": "", "citations": [], "motif_refus": "hors sujet"})
    with TestClient(create_app(fake_pipeline(llm), connect=db)) as client:
        body = client.post("/ask", json={"question": "Quel temps fera-t-il demain ?"}).json()
        stats = client.get("/stats").json()
    assert body["refused"] is True and body["refusal_reason"] == "modele"
    assert body["model_refusal_reason"] == "hors sujet" and body["citations"] == []
    assert stats["taux_refus"] == 1.0


@needs_db
def test_llm_failure_returns_502(db):
    import httpx

    llm = FakeLLM(error=httpx.ConnectError("Ollama arrêté"))
    with TestClient(create_app(fake_pipeline(llm), connect=db)) as client:
        r = client.post("/ask", json={"question": "Une question sur les acheteurs ?"})
    assert r.status_code == 502
