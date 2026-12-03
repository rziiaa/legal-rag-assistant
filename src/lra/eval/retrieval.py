"""Évaluation comparative de la recherche sur le jeu de test.

Usage :
    python -m lra.eval.retrieval --split test \
        --methods keyword vector:bge-m3 vector:qwen3-0.6b vector:e5-large hybrid:bge-m3 rerank:bge-m3

Pour chaque question avec réponse : la méthode renvoie ses K premiers articles, à la date de la
question (as_of) ou à la date du corpus. On mesure :
- hit@k : l'article attendu est dans les k premiers (pour les questions à plusieurs articles,
  il faut tous les trouver) ;
- recall@k : part des articles attendus trouvés ;
- MRR : moyenne de 1 / rang du premier article attendu.
Chaque moyenne est donnée avec un intervalle de confiance à 95 % (bootstrap). Pour les questions
sans réponse, on garde le meilleur score, qui servira à calibrer le seuil de refus.

Écrit eval/runs/retrieval_<date>_<split>.json et .md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

from lra.eval.metrics import (
    bootstrap_ci,
    expected_of,
    hit_at_k,
    paired_bootstrap_diff,
    recall_at_k,
    reciprocal_rank,
)

KS = (1, 3, 5, 10)
REPO = Path(__file__).resolve().parents[3]


def load_questions(path: Path, split: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if split == "all" or r["split"] == split]


def score_question(question: dict, retrieved: list[str]) -> dict:
    expected, mode = expected_of(question)
    out = {f"hit@{k}": hit_at_k(retrieved, expected, mode, k) for k in KS}
    out.update({f"recall@{k}": recall_at_k(retrieved, expected, k) for k in KS})
    out["rr"] = reciprocal_rank(retrieved, expected)
    return out


def summarize(per_question: list[dict]) -> dict:
    answerable = [p for p in per_question if p["answerable"]]
    summary: dict = {"n_answerable": len(answerable)}
    for metric in [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS] + ["rr"]:
        mean, lo, hi = bootstrap_ci([p["scores"][metric] for p in answerable])
        summary[metric] = {"mean": mean, "ci95": [lo, hi]}
    lat = sorted(p["latency_ms"] for p in per_question)
    summary["latency_ms_median"] = lat[len(lat) // 2] if lat else None
    return summary


class Runner:
    """Charge chaque modèle une seule fois et expose une fonction de recherche par méthode."""

    def __init__(self, conn, device: str | None = None) -> None:
        self.conn = conn
        self.device = device
        self.encoders: dict = {}
        self.scorer = None

    def encoder(self, config: str):
        if config not in self.encoders:
            from lra.embeddings.models import SentenceTransformerEncoder

            self.encoders[config] = SentenceTransformerEncoder(config, device=self.device)
        return self.encoders[config]

    def search(self, method: str, query: str, k: int, as_of: str) -> list[tuple[str, float]]:
        from lra.retrieval import hybrid, keyword, vector

        name, _, config = method.partition(":")
        if name == "keyword":
            return [(h.num, h.score) for h in keyword.search(self.conn, query, k, as_of)]
        if name == "vector":
            return [(h.num, h.score) for h in vector.search(self.conn, self.encoder(config), query, k, as_of)]
        if name == "hybrid":
            return [
                (f.hit.num, f.hit.score)
                for f in hybrid.search(self.conn, self.encoder(config), query, k, as_of)
            ]
        if name == "rerank":
            from lra.retrieval.rerank import CANDIDATES, CrossEncoderScorer, rerank

            if self.scorer is None:
                self.scorer = CrossEncoderScorer(device=self.device)
            cands = hybrid.search(self.conn, self.encoder(config), query, CANDIDATES, as_of)
            return [(r.fused.hit.num, r.rerank_score) for r in rerank(query, cands, self.scorer, k)]
        raise ValueError(f"méthode inconnue : {method}")


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def fmt(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{m['mean']:.2f} [{lo:.2f}-{hi:.2f}]"


def to_markdown(results: dict) -> str:
    lines = [
        f"# Recherche : split {results['split']}, {results['n_answerable']} questions avec réponse",
        "",
        (
            f"Date du corpus : {results['corpus_date']}. Commit : {results['git_commit']}. "
            "Moyennes avec intervalle de confiance à 95 % (bootstrap)."
        ),
        "",
        "| Méthode | hit@1 | hit@5 | hit@10 | recall@10 | MRR | Latence médiane (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for method, s in results["summary"].items():
        lines.append(
            f"| {method} | {fmt(s['hit@1'])} | {fmt(s['hit@5'])} | {fmt(s['hit@10'])} | "
            f"{fmt(s['recall@10'])} | {fmt(s['rr'])} | {s['latency_ms_median']:.0f} |"
        )
    if results.get("paired_vs_keyword"):
        lines += ["", "Écart de hit@5 par rapport aux mots-clés (mêmes questions) :", ""]
        lines += ["| Méthode | Écart | IC 95 % | Conclusion |", "| --- | --- | --- | --- |"]
        for method, (d, lo, hi) in results["paired_vs_keyword"].items():
            verdict = "meilleure" if lo > 0 else ("moins bonne" if hi < 0 else "pas de différence démontrée")
            lines.append(f"| {method} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {verdict} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--questions", type=Path, default=REPO / "eval" / "questions.jsonl")
    p.add_argument("--split", choices=["dev", "test", "all"], default="test")
    p.add_argument(
        "--methods", nargs="+", default=["keyword", "vector:bge-m3", "hybrid:bge-m3", "rerank:bge-m3"]
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=REPO / "eval" / "runs")
    a = p.parse_args()

    import psycopg

    from lra.config import database_url
    from lra.retrieval.keyword import corpus_date

    questions = load_questions(a.questions, a.split)
    results: dict = {"split": a.split, "methods": a.methods, "k": a.k, "git_commit": git_commit()}
    per_method: dict[str, list[dict]] = {}
    with psycopg.connect(database_url()) as conn:
        results["corpus_date"] = corpus_date(conn)
        runner = Runner(conn, a.device)
        for method in a.methods:
            rows = []
            runner.search(
                method, "échauffement", 1, results["corpus_date"]
            )  # charge les modèles avant de mesurer
            for q in questions:
                as_of = q.get("as_of") or results["corpus_date"]
                started = time.perf_counter()
                hits = runner.search(method, q["question"], a.k, as_of)
                latency = (time.perf_counter() - started) * 1000
                retrieved = [num for num, _ in hits]
                row = {
                    "id": q["id"],
                    "category": q["category"],
                    "answerable": q["answerable"],
                    "retrieved": retrieved,
                    "top_score": hits[0][1] if hits else None,
                    "latency_ms": latency,
                }
                if q["answerable"]:
                    row["scores"] = score_question(q, retrieved)
                rows.append(row)
            per_method[method] = rows
            print(f"{method} : termine", flush=True)

    results["n_answerable"] = sum(q["answerable"] for q in questions)
    results["summary"] = {m: summarize(rows) for m, rows in per_method.items()}
    if "keyword" in per_method:
        base = [r["scores"]["hit@5"] for r in per_method["keyword"] if r["answerable"]]
        results["paired_vs_keyword"] = {
            m: paired_bootstrap_diff([r["scores"]["hit@5"] for r in rows if r["answerable"]], base)
            for m, rows in per_method.items()
            if m != "keyword"
        }
    results["per_question"] = per_method

    a.out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S")
    base_name = a.out / f"retrieval_{stamp}_{a.split}"
    base_name.with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = to_markdown(results)
    base_name.with_suffix(".md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Resultats ecrits dans {base_name}.json et .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
