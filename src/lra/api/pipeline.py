"""Chaîne complète utilisée par l'API : recherche hybride, reranking, génération.

Les modèles (embedding, reranker, LLM) sont chargés au premier usage puis gardés en mémoire.
Un verrou sérialise les appels aux modèles : une seule carte graphique de 8 Go, pas de calculs
en parallèle.

Réglages lus dans l'environnement (voir .env.example) :
- LRA_LLM : modèle de génération, par défaut ministral-3:3b, le meilleur modèle local sur
  le taux de bonnes décisions mesuré au jalon 6 ;
- LRA_REFUSAL_THRESHOLD : seuil de refus avant le modèle, désactivé par défaut (le seuil
  calibré sur dev, 0,1, n'aidait que qwen3:4b) ;
- LRA_PRICE_INPUT_PER_MTOK et LRA_PRICE_OUTPUT_PER_MTOK : prix en dollars par million de jetons
  d'un modèle hébergé, pour estimer le coût. Sans eux, le coût d'un modèle hébergé reste inconnu.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

import psycopg

from lra.generation.answer import Answer, answer_question
from lra.generation.llm import LLM, PROVIDERS, make_llm
from lra.generation.prompt import Passage, Prompt, load_prompt
from lra.retrieval import hybrid
from lra.retrieval.rerank import CANDIDATES, RerankedHit, Scorer, rerank

LEGIFRANCE_ARTICLE_URL = "https://www.legifrance.gouv.fr/codes/article_lc/{id}"


def legifrance_url(article_id: str) -> str:
    return LEGIFRANCE_ARTICLE_URL.format(id=article_id)


def _env(name: str, default: str) -> str:
    """Valeur de la variable, ou le défaut si elle est absente ou vide (cas des lignes vides du .env)."""
    return os.environ.get(name, "").strip() or default


def _optional_float(name: str) -> float | None:
    value = os.environ.get(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    llm: str = "ministral-3:3b"
    prompt: str = "answer_v1"
    embedding_config: str = "bge-m3"
    top: int = 5
    threshold: float | None = None
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm=_env("LRA_LLM", cls.llm),
            prompt=_env("LRA_PROMPT", cls.prompt),
            embedding_config=_env("LRA_EMBEDDING_CONFIG", cls.embedding_config),
            top=int(_env("LRA_TOP", str(cls.top))),
            threshold=_optional_float("LRA_REFUSAL_THRESHOLD"),
            price_input_per_mtok=_optional_float("LRA_PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=_optional_float("LRA_PRICE_OUTPUT_PER_MTOK"),
        )

    @property
    def hosted(self) -> bool:
        return self.llm.partition(":")[0] in PROVIDERS


def estimate_cost(settings: Settings, prompt_tokens: int | None, output_tokens: int | None) -> float | None:
    """0 pour un modèle local ; jetons x prix pour un modèle hébergé ; None si on ne sait pas."""
    if not settings.hosted:
        return 0.0
    if (
        settings.price_input_per_mtok is None
        or settings.price_output_per_mtok is None
        or prompt_tokens is None
        or output_tokens is None
    ):
        return None
    return (
        prompt_tokens * settings.price_input_per_mtok + output_tokens * settings.price_output_per_mtok
    ) / 1_000_000


@dataclass
class SearchResult:
    hits: list[RerankedHit]
    retrieval_ms: float


@dataclass
class AskResult:
    answer: Answer
    hits: list[RerankedHit]
    retrieval_ms: float
    cost_usd: float | None


@dataclass
class Pipeline:
    settings: Settings = field(default_factory=Settings.from_env)
    encoder: object | None = None
    scorer: Scorer | None = None
    llm: LLM | None = None
    prompt: Prompt | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def loaded(self) -> bool:
        return self.encoder is not None and self.scorer is not None

    def preload(self) -> None:
        """Charge tous les modèles tout de suite, pour que la première question ne soit pas lente."""
        with self._lock:
            self._ensure_retrieval()
            self._ensure_generation()

    def _ensure_retrieval(self) -> None:
        if self.encoder is None:
            from lra.embeddings.models import SentenceTransformerEncoder

            self.encoder = SentenceTransformerEncoder(self.settings.embedding_config)
        if self.scorer is None:
            from lra.retrieval.rerank import CrossEncoderScorer

            self.scorer = CrossEncoderScorer()

    def _ensure_generation(self) -> None:
        if self.llm is None:
            self.llm = make_llm(self.settings.llm)
        if self.prompt is None:
            self.prompt = load_prompt(self.settings.prompt)

    def search(self, conn: psycopg.Connection, query: str, k: int, as_of: str | None) -> SearchResult:
        start = time.perf_counter()
        with self._lock:
            self._ensure_retrieval()
            candidates = hybrid.search(conn, self.encoder, query, CANDIDATES, as_of)
            hits = rerank(query, candidates, self.scorer, k)
        return SearchResult(hits, (time.perf_counter() - start) * 1000)

    def ask(self, conn: psycopg.Connection, question: str, as_of: str | None) -> AskResult:
        found = self.search(conn, question, self.settings.top, as_of)
        passages = [
            Passage(
                h.fused.hit.num,
                h.fused.hit.path,
                h.fused.hit.text,
                h.fused.hit.date_debut,
                h.fused.hit.date_fin,
            )
            for h in found.hits
        ]
        top_score = found.hits[0].rerank_score if found.hits else None
        with self._lock:
            self._ensure_generation()
            answer = answer_question(
                question, passages, self.llm, self.prompt, top_score, self.settings.threshold
            )
        cost = estimate_cost(self.settings, answer.prompt_tokens, answer.output_tokens)
        return AskResult(answer, found.hits, found.retrieval_ms, cost)
