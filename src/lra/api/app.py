"""API HTTP de LexCommande.

Lancement :
    uvicorn lra.api.app:app --host 127.0.0.1 --port 8000

Documentation interactive : http://127.0.0.1:8000/docs

Routes :
- GET  /         : interface web ;
- GET  /health   : état de la base et des modèles ;
- POST /search   : articles les plus pertinents (hybride + reranking), sans génération ;
- POST /ask      : réponse générée avec citations, ou refus ;
- POST /feedback : retour utile / pas utile sur une réponse ;
- GET  /stats    : latence, coût, taux de refus et retours sur une période.

Chaque appel à /ask et /search est journalisé dans la table query_log et sur la sortie standard
(une ligne JSON par requête).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from datetime import date
from importlib import resources
from typing import Annotated, Literal
from uuid import UUID

import httpx
import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lra.api import store
from lra.api.pipeline import Pipeline, legifrance_url
from lra.config import database_url, load_dotenv
from lra.retrieval.keyword import corpus_date
from lra.retrieval.rerank import CANDIDATES, RerankedHit

log = logging.getLogger("lra.api")

DISCLAIMER = (
    "Information sur le Code de la commande publique, pas un conseil juridique. "
    "Les textes évoluent : vérifier sur Légifrance."
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=10, ge=1, le=CANDIDATES)
    as_of: date | None = Field(default=None, description="Date d'applicabilité, par défaut celle du corpus")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    as_of: date | None = Field(default=None, description="Date d'applicabilité, par défaut celle du corpus")


class FeedbackRequest(BaseModel):
    query_id: UUID
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


class Article(BaseModel):
    num: str
    id: str
    url: str
    path: str
    date_debut: str
    date_fin: str | None
    score: float
    extract: str


class SearchResponse(BaseModel):
    query_id: UUID
    as_of: str
    results: list[Article]
    retrieval_ms: float


class Citation(BaseModel):
    num: str
    url: str
    path: str


class AskResponse(BaseModel):
    query_id: UUID
    question: str
    as_of: str
    refused: bool
    refusal_reason: str
    model_refusal_reason: str
    answer: str
    citations: list[Citation]
    invalid_citations: list[str]
    no_valid_source: bool
    sources: list[Article]
    model: str
    prompt_version: str
    retrieval_ms: float
    llm_ms: float | None
    total_ms: float
    cost_usd: float | None
    disclaimer: str = DISCLAIMER


def _article(h: RerankedHit, extract_chars: int = 400) -> Article:
    hit = h.fused.hit
    text = hit.text.replace("\n", " ")
    return Article(
        num=hit.num,
        id=hit.id,
        url=legifrance_url(hit.id),
        path=hit.path,
        date_debut=hit.date_debut,
        date_fin=hit.date_fin,
        score=round(h.rerank_score, 4),
        extract=text if len(text) <= extract_chars else text[:extract_chars] + " [...]",
    )


def get_conn(request: Request) -> Iterator[psycopg.Connection]:
    """Une connexion par requête, fermée à la fin ; validée si tout s'est bien passé."""
    try:
        conn = request.app.state.connect()
    except psycopg.Error as exc:
        raise HTTPException(503, "base de données injoignable") from exc
    with conn:
        yield conn


Conn = Annotated[psycopg.Connection, Depends(get_conn)]


def _emit(record: store.LogRecord, query_id: UUID) -> None:
    log.info(json.dumps({"query_id": str(query_id), **record.__dict__}, ensure_ascii=False, default=str))


def create_app(
    pipeline: Pipeline | None = None, connect: Callable[[], psycopg.Connection] | None = None
) -> FastAPI:
    pipeline = pipeline or Pipeline()
    connect = connect or (lambda: psycopg.connect(database_url(), connect_timeout=5))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        from lra.db.load import apply_schema

        try:
            with connect() as conn:
                apply_schema(conn)  # idempotent : crée les tables du journal si besoin
        except psycopg.Error as exc:
            log.warning("base injoignable au démarrage : %s", exc)
        if os.environ.get("LRA_PRELOAD_MODELS") == "1":
            pipeline.preload()
        yield

    app = FastAPI(
        title="LexCommande",
        description="Assistant RAG sur le Code de la commande publique, avec citations et refus explicite.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.connect = connect

    index_html = resources.files("lra.api").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        """Interface web : une page qui appelle /health, /ask et /feedback."""
        return index_html

    @app.get("/health")
    def health() -> dict:
        try:
            with connect() as conn:
                corpus = corpus_date(conn)
        except (psycopg.Error, RuntimeError) as exc:
            raise HTTPException(503, f"base indisponible : {exc}") from exc
        return {
            "status": "ok",
            "corpus_date": corpus,
            "llm": pipeline.settings.llm,
            "embedding_config": pipeline.settings.embedding_config,
            "models_loaded": pipeline.loaded,
        }

    @app.post("/search")
    def search(body: SearchRequest, conn: Conn) -> SearchResponse:
        start = time.perf_counter()
        as_of = body.as_of.isoformat() if body.as_of else corpus_date(conn)
        found = pipeline.search(conn, body.query, body.k, as_of)
        record = store.LogRecord(
            endpoint="search",
            question=body.query,
            as_of=as_of,
            embedding_config=pipeline.settings.embedding_config,
            top_score=found.hits[0].rerank_score if found.hits else None,
            retrieval_ms=found.retrieval_ms,
            total_ms=(time.perf_counter() - start) * 1000,
        )
        query_id = store.log_query(conn, record)
        _emit(record, query_id)
        return SearchResponse(
            query_id=query_id,
            as_of=as_of,
            results=[_article(h) for h in found.hits],
            retrieval_ms=round(found.retrieval_ms, 1),
        )

    @app.post("/ask")
    def ask(body: AskRequest, conn: Conn) -> AskResponse:
        start = time.perf_counter()
        as_of = body.as_of.isoformat() if body.as_of else corpus_date(conn)
        try:
            result = pipeline.ask(conn, body.question, as_of)
        except (httpx.HTTPError, RuntimeError) as exc:
            log.error("échec de la génération : %s", exc)
            raise HTTPException(502, f"génération impossible : {exc}") from exc
        a = result.answer
        total_ms = (time.perf_counter() - start) * 1000
        record = store.LogRecord(
            endpoint="ask",
            question=body.question,
            as_of=as_of,
            model=a.model,
            prompt_version=a.prompt_version,
            embedding_config=pipeline.settings.embedding_config,
            refused=a.refused,
            refusal_reason=a.refusal_reason,
            citations=a.citations,
            invalid_citations=a.invalid_citations,
            top_score=a.top_score,
            retrieval_ms=result.retrieval_ms,
            llm_ms=a.llm_latency_ms,
            total_ms=total_ms,
            prompt_tokens=a.prompt_tokens,
            output_tokens=a.output_tokens,
            cost_usd=result.cost_usd,
        )
        query_id = store.log_query(conn, record)
        _emit(record, query_id)
        by_num = {h.fused.hit.num: h.fused.hit for h in result.hits}
        return AskResponse(
            query_id=query_id,
            question=body.question,
            as_of=as_of,
            refused=a.refused,
            refusal_reason=a.refusal_reason,
            model_refusal_reason=a.model_refusal_reason,
            answer=a.answer,
            citations=[
                Citation(num=n, url=legifrance_url(by_num[n].id), path=by_num[n].path) for n in a.citations
            ],
            invalid_citations=a.invalid_citations,
            no_valid_source=a.no_valid_source,
            sources=[_article(h) for h in result.hits],
            model=a.model,
            prompt_version=a.prompt_version,
            retrieval_ms=round(result.retrieval_ms, 1),
            llm_ms=None if a.llm_latency_ms is None else round(a.llm_latency_ms, 1),
            total_ms=round(total_ms, 1),
            cost_usd=result.cost_usd,
        )

    @app.post("/feedback", status_code=201)
    def feedback(body: FeedbackRequest, conn: Conn) -> dict:
        rating = 1 if body.rating == "up" else -1
        try:
            feedback_id = store.save_feedback(conn, body.query_id, rating, body.comment)
        except LookupError as exc:
            raise HTTPException(404, "requête inconnue") from exc
        log.info(json.dumps({"feedback_id": feedback_id, "query_id": str(body.query_id), "rating": rating}))
        return {"id": feedback_id}

    @app.get("/stats")
    def get_stats(conn: Conn, days: Annotated[int, Query(ge=1, le=365)] = 7) -> dict:
        return store.stats(conn, days)

    return app


def _make_default_app() -> FastAPI:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return create_app()


app = _make_default_app()
