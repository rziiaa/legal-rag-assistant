"""Journal des requêtes, retours utilisateurs et indicateurs, stockés dans PostgreSQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import psycopg

INSERT_LOG_SQL = """
INSERT INTO query_log (
    endpoint, question, as_of, model, prompt_version, embedding_config, refused, refusal_reason,
    citations, invalid_citations, top_score, retrieval_ms, llm_ms, total_ms,
    prompt_tokens, output_tokens, cost_usd
) VALUES (
    %(endpoint)s, %(question)s, %(as_of)s, %(model)s, %(prompt_version)s, %(embedding_config)s,
    %(refused)s, %(refusal_reason)s, %(citations)s, %(invalid_citations)s, %(top_score)s,
    %(retrieval_ms)s, %(llm_ms)s, %(total_ms)s, %(prompt_tokens)s, %(output_tokens)s, %(cost_usd)s
)
RETURNING id
"""

STATS_SQL = """
SELECT
    count(*) FILTER (WHERE endpoint = 'ask'),
    count(*) FILTER (WHERE endpoint = 'search'),
    avg(refused::int) FILTER (WHERE endpoint = 'ask'),
    avg((cardinality(citations) = 0)::int) FILTER (WHERE endpoint = 'ask' AND NOT refused),
    percentile_cont(0.5) WITHIN GROUP (ORDER BY total_ms) FILTER (WHERE endpoint = 'ask'),
    percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms) FILTER (WHERE endpoint = 'ask'),
    percentile_cont(0.5) WITHIN GROUP (ORDER BY retrieval_ms),
    sum(cost_usd) FILTER (WHERE endpoint = 'ask'),
    count(*) FILTER (WHERE endpoint = 'ask' AND cost_usd IS NULL)
FROM query_log
WHERE created_at >= now() - make_interval(days => %(days)s)
"""

FEEDBACK_STATS_SQL = """
SELECT count(*) FILTER (WHERE f.rating = 1), count(*) FILTER (WHERE f.rating = -1)
FROM feedback f JOIN query_log q ON q.id = f.query_id
WHERE q.created_at >= now() - make_interval(days => %(days)s)
"""


@dataclass
class LogRecord:
    endpoint: str
    question: str
    embedding_config: str
    retrieval_ms: float
    total_ms: float
    as_of: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    refused: bool | None = None
    refusal_reason: str | None = None
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    top_score: float | None = None
    llm_ms: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


def log_query(conn: psycopg.Connection, record: LogRecord) -> UUID:
    row = conn.execute(INSERT_LOG_SQL, record.__dict__).fetchone()
    conn.commit()
    return row[0]


def save_feedback(conn: psycopg.Connection, query_id: UUID, rating: int, comment: str = "") -> int:
    """Enregistre un retour. LookupError si la requête n'existe pas."""
    if conn.execute("SELECT 1 FROM query_log WHERE id = %s", (query_id,)).fetchone() is None:
        raise LookupError(str(query_id))
    row = conn.execute(
        "INSERT INTO feedback (query_id, rating, comment) VALUES (%s, %s, %s) RETURNING id",
        (query_id, rating, comment),
    ).fetchone()
    conn.commit()
    return row[0]


def _round(value, digits: int = 3):
    return None if value is None else round(float(value), digits)


def stats(conn: psycopg.Connection, days: int = 7) -> dict:
    (asks, searches, refusal, no_source, p50, p95, retr_p50, cost, cost_unknown) = conn.execute(
        STATS_SQL, {"days": days}
    ).fetchone()
    up, down = conn.execute(FEEDBACK_STATS_SQL, {"days": days}).fetchone()
    return {
        "periode_jours": days,
        "questions": asks,
        "recherches": searches,
        "taux_refus": _round(refusal),
        "taux_reponses_sans_source_valide": _round(no_source),
        "latence_ask_p50_ms": _round(p50, 0),
        "latence_ask_p95_ms": _round(p95, 0),
        "latence_recherche_p50_ms": _round(retr_p50, 0),
        "cout_total_usd": _round(cost, 6),
        "questions_cout_inconnu": cost_unknown,
        "retours_utiles": up,
        "retours_pas_utiles": down,
    }
