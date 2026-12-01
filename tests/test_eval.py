import json
from pathlib import Path

import pytest

from lra.eval.metrics import (
    bootstrap_ci,
    expected_of,
    hit_at_k,
    paired_bootstrap_diff,
    recall_at_k,
    reciprocal_rank,
)
from lra.eval.retrieval import score_question, summarize, to_markdown

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def test_hit_any_and_all():
    retrieved = ["A", "B", "C", "D"]
    assert hit_at_k(retrieved, ["C", "Z"], "any", 3) == 1.0
    assert hit_at_k(retrieved, ["C", "Z"], "any", 2) == 0.0
    assert hit_at_k(retrieved, ["A", "D"], "all", 3) == 0.0
    assert hit_at_k(retrieved, ["A", "D"], "all", 4) == 1.0


def test_recall_and_rr():
    assert recall_at_k(["A", "B", "C"], ["A", "C", "Z"], 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(["A", "B", "C"], ["C"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["A"], ["Z"]) == 0.0


def test_expected_of():
    assert expected_of({"expected_all": ["A", "B"], "expected_any": []}) == (["A", "B"], "all")
    assert expected_of({"expected_all": [], "expected_any": ["A"]}) == (["A"], "any")


def test_bootstrap_is_deterministic_and_brackets_mean():
    values = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    mean, lo, hi = bootstrap_ci(values)
    assert mean == pytest.approx(0.7) and lo <= mean <= hi
    assert bootstrap_ci(values) == (mean, lo, hi)


def test_paired_diff_detects_clear_gap_and_requires_same_length():
    better, worse = [1.0] * 30, [0.0] * 30
    d, lo, _hi = paired_bootstrap_diff(better, worse)
    assert d == 1.0 and lo > 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_summary_and_markdown():
    q = {"expected_any": ["A"], "expected_all": []}
    rows = [
        {"answerable": True, "scores": score_question(q, ["A", "B"]), "latency_ms": 10.0},
        {"answerable": True, "scores": score_question(q, ["B", "A"]), "latency_ms": 20.0},
        {"answerable": False, "latency_ms": 30.0},
    ]
    s = summarize(rows)
    assert s["n_answerable"] == 2
    assert s["hit@1"]["mean"] == 0.5 and s["rr"]["mean"] == pytest.approx(0.75)
    md = to_markdown(
        {
            "split": "test",
            "n_answerable": 2,
            "corpus_date": "2026-11-08",
            "git_commit": "abc",
            "summary": {"keyword": s},
        }
    )
    assert "| keyword | 0.50" in md


def test_questions_file_is_consistent():
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 60 and len({r["id"] for r in rows}) == 60
    for r in rows:
        assert r["split"] in ("dev", "test")
        has_expected = bool(r["expected_any"] or r["expected_all"])
        assert r["answerable"] == has_expected
        if r["answerable"]:
            assert r["evidence"], r["id"]
    assert sum(r["split"] == "dev" for r in rows) == 20
