"""Vérifie un échantillon d'articles du corpus contre l'API Légifrance (portail PISTE).

Usage :
    python -m lra.verify.piste [--sample 30] [--seed 20261108] [--sandbox]

Identifiants : PISTE_CLIENT_ID et PISTE_CLIENT_SECRET dans .env (jamais affichés ni écrits).
L'application PISTE doit être abonnée à l'API Légifrance, avec ses conditions d'utilisation acceptées.

Pour chaque article tiré au hasard parmi ceux applicables à la date du corpus, on interroge
consult/getArticle avec son identifiant de version (LEGIARTI...) et on compare :
- le numéro et l'état ;
- le texte, après normalisation des espaces (identique, quasi identique, ou différent) ;
- s'il a été modifié depuis l'instantané : fin de vigueur fixée, ou état autre que VIGUEUR.

Rapport : eval/runs/piste_check_<horodatage>.json et .md. L'archive LEGI reste la source de vérité :
ce contrôle sert à détecter une erreur de parsing ou un texte devenu périmé, pas à corriger le corpus.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import random
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import psycopg

from lra.config import database_url, load_dotenv
from lra.db.applicability import APPLICABLE_SQL, applicable_params
from lra.eval.generation import RUNS, stamp
from lra.eval.retrieval import git_commit
from lra.retrieval.keyword import corpus_date

# Adresses officielles (guide utilisateur PISTE) ; l'API Légifrance est exposée sous lf-engine-app.
ENDPOINTS = {
    "production": ("https://oauth.piste.gouv.fr/api/oauth/token", "https://api.piste.gouv.fr"),
    "sandbox": ("https://sandbox-oauth.piste.gouv.fr/api/oauth/token", "https://sandbox-api.piste.gouv.fr"),
}
LEGIFRANCE_PATH = "/dila/legifrance/lf-engine-app"
NEAR_IDENTICAL = 0.98
OPEN_END_YEAR = 2999


def normalize(text: str) -> str:
    """Compare le fond, pas la mise en forme : Unicode NFKC, espaces et retours à la ligne fusionnés."""
    text = unicodedata.normalize("NFKC", text).replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


def html_to_text(html: str) -> str:
    if not html:
        return ""
    from lxml import html as lxml_html

    return lxml_html.fromstring(f"<div>{html}</div>").text_content()


def ms_to_date(value) -> str | None:
    """Les dates de l'API sont des millisecondes depuis 1970 ; minuit à Paris peut tomber la veille en UTC."""
    if value in (None, ""):
        return None
    moment = dt.datetime.fromtimestamp(int(value) / 1000, dt.UTC) + dt.timedelta(hours=12)
    return moment.date().isoformat()


@dataclass
class Check:
    id: str
    num: str
    status: str  # identique, quasi_identique, different, introuvable, erreur
    similarity: float | None = None
    num_ok: bool | None = None
    etat_corpus: str | None = None
    etat_api: str | None = None
    date_fin_api: str | None = None
    modified_since_snapshot: bool | None = None
    detail: str = ""


def compare(local: dict, article: dict) -> Check:
    api_text = article.get("texte") or html_to_text(article.get("texteHtml", ""))
    ratio = difflib.SequenceMatcher(None, normalize(local["text"]), normalize(api_text)).ratio()
    if ratio == 1.0:
        status = "identique"
    elif ratio >= NEAR_IDENTICAL:
        status = "quasi_identique"
    else:
        status = "different"
    date_fin = ms_to_date(article.get("dateFin"))
    etat_api = article.get("etat")
    ended = date_fin is not None and int(date_fin[:4]) < OPEN_END_YEAR
    return Check(
        id=local["id"],
        num=local["num"],
        status=status,
        similarity=round(ratio, 4),
        num_ok=str(article.get("num", "")).strip() == local["num"],
        etat_corpus=local["etat"],
        etat_api=etat_api,
        date_fin_api=date_fin,
        modified_since_snapshot=ended or (etat_api is not None and etat_api != "VIGUEUR"),
    )


class PisteClient:
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        env: str = "production",
        transport: httpx.BaseTransport | None = None,
        min_interval: float = 0.5,
    ):
        self.token_url, base = ENDPOINTS[env]
        self.api_url = base + LEGIFRANCE_PATH
        self._credentials = {"client_id": client_id, "client_secret": client_secret}
        self.http = httpx.Client(timeout=30, transport=transport)
        self.min_interval = min_interval
        self._token: str | None = None
        self._last = 0.0

    def _authenticate(self) -> None:
        r = self.http.post(
            self.token_url, data={"grant_type": "client_credentials", "scope": "openid", **self._credentials}
        )
        if r.status_code != 200:
            raise RuntimeError(f"jeton PISTE refusé (HTTP {r.status_code}) : vérifier les identifiants")
        self._token = r.json()["access_token"]

    def get_article(self, article_id: str) -> dict | None:
        """Article par identifiant de version ; None s'il n'existe pas côté Légifrance."""
        if self._token is None:
            self._authenticate()
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(2):
            r = self.http.post(
                f"{self.api_url}/consult/getArticle",
                json={"id": article_id},
                headers={"Authorization": f"Bearer {self._token}", "Accept": "application/json"},
            )
            self._last = time.monotonic()
            if r.status_code == 401 and attempt == 0:  # jeton expiré : on en redemande un
                self._authenticate()
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json().get("article")
        return None


def sample_articles(conn: psycopg.Connection, as_of: str, n: int, seed: int) -> list[dict]:
    rows = conn.execute(
        f"SELECT id, num, etat, text FROM article_version WHERE {APPLICABLE_SQL} ORDER BY id",
        applicable_params(as_of),
    ).fetchall()
    chosen = random.Random(seed).sample(rows, min(n, len(rows)))
    return [dict(zip(("id", "num", "etat", "text"), r, strict=True)) for r in chosen]


def run(client: PisteClient, articles: list[dict]) -> list[Check]:
    checks = []
    for local in articles:
        try:
            article = client.get_article(local["id"])
        except httpx.HTTPStatusError as exc:
            # Le code HTTP suffit à diagnostiquer (403 : API non souscrite ou CGU non acceptées).
            checks.append(
                Check(local["id"], local["num"], "erreur", detail=f"HTTP {exc.response.status_code}")
            )
            continue
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
            checks.append(Check(local["id"], local["num"], "erreur", detail=type(exc).__name__))
            continue
        if not article:
            checks.append(Check(local["id"], local["num"], "introuvable"))
            continue
        checks.append(compare(local, article))
    return checks


@dataclass
class Report:
    corpus_date: str
    env: str
    seed: int
    git_commit: str | None
    checks: list[Check] = field(default_factory=list)

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for c in self.checks:
            counts[c.status] = counts.get(c.status, 0) + 1
        compared = [c for c in self.checks if c.similarity is not None]
        return {
            "n": len(self.checks),
            "statuts": counts,
            "numero_identique": sum(bool(c.num_ok) for c in compared),
            "modifies_depuis_instantane": sum(bool(c.modified_since_snapshot) for c in compared),
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            f"# Vérification PISTE du corpus du {self.corpus_date}",
            "",
            (
                f"Environnement {self.env}, échantillon de {s['n']} articles (graine {self.seed}), "
                f"commit {self.git_commit}."
            ),
            "",
            "| Statut | Articles |",
            "| --- | --- |",
            *[f"| {k} | {v} |" for k, v in sorted(s["statuts"].items())],
            "",
            (
                f"Numéro identique : {s['numero_identique']}. "
                f"Modifiés depuis l'instantané : {s['modifies_depuis_instantane']}."
            ),
            "",
        ]
        odd = [c for c in self.checks if c.status != "identique" or c.modified_since_snapshot]
        if odd:
            lines += [
                "| Article | Statut | Similarité | État API | Fin de vigueur API |",
                "| --- | --- | --- | --- | --- |",
            ]
            lines += [
                f"| {c.num} ({c.id}) | {c.status} | {c.similarity} | {c.etat_api} | {c.date_fin_api} |"
                for c in odd
            ]
        return "\n".join(lines) + "\n"


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sample", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261108)
    p.add_argument("--sandbox", action="store_true", help="environnement bac à sable de PISTE")
    p.add_argument("--out", type=Path, default=RUNS)
    a = p.parse_args()

    client_id, secret = os.environ.get("PISTE_CLIENT_ID"), os.environ.get("PISTE_CLIENT_SECRET")
    if not client_id or not secret:
        print("PISTE_CLIENT_ID et PISTE_CLIENT_SECRET manquent dans .env", file=sys.stderr)
        return 2
    env = "sandbox" if a.sandbox else "production"

    with psycopg.connect(database_url(), connect_timeout=5) as conn:
        as_of = corpus_date(conn)
        articles = sample_articles(conn, as_of, a.sample, a.seed)

    client = PisteClient(client_id, secret, env)
    report = Report(as_of, env, a.seed, git_commit())
    for i, check in enumerate(run(client, articles), 1):
        print(f"[{i}/{len(articles)}] {check.num:<12} {check.status} {check.detail}".rstrip())
        report.checks.append(check)

    a.out.mkdir(parents=True, exist_ok=True)
    base = a.out / f"piste_check_{stamp()}"
    payload = {**{k: v for k, v in asdict(report).items() if k != "checks"}, "summary": report.summary()}
    payload["checks"] = [asdict(c) for c in report.checks]
    base.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    base.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
    print(json.dumps(report.summary(), ensure_ascii=False))
    print(f"rapport : {base}.json / .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
