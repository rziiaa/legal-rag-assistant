import json

import pytest

from lra.eval.generation import (
    agreement,
    apply_threshold,
    calibrate,
    generate,
    judge_rows,
    normalize_verdict,
    question_outcome,
    read_jsonl,
    summarize_model,
)
from lra.generation.llm import LLMResult
from lra.generation.prompt import load_prompt

Q_OK = {
    "id": "q1",
    "split": "dev",
    "category": "directe",
    "answerable": True,
    "question": "Seuil écrit ?",
    "expected_any": ["R2112-1"],
    "expected_all": [],
    "reference_answer": "25 000 euros HT.",
    "evidence": [{"num": "R2112-1", "excerpt": "...25 000 euros..."}],
}
Q_NO = {
    "id": "q2",
    "split": "dev",
    "category": "hors_sujet",
    "answerable": False,
    "question": "Impôt ?",
    "expected_any": [],
    "expected_all": [],
    "reference_answer": "",
    "evidence": [],
}
QUESTIONS = {"q1": Q_OK, "q2": Q_NO}
PASSAGES = {
    "questions": [
        {
            "id": "q1",
            "top_score": 0.9,
            "passages": [
                {
                    "num": "R2112-1",
                    "path": "P",
                    "text": "25 000 euros.",
                    "date_debut": "2019-04-01",
                    "date_fin": None,
                }
            ],
        },
        {
            "id": "q2",
            "top_score": 0.001,
            "passages": [
                {
                    "num": "R2191-7",
                    "path": "P",
                    "text": "Avance.",
                    "date_debut": "2019-04-01",
                    "date_fin": None,
                }
            ],
        },
    ]
}


class ScriptedLLM:
    """Répond selon la question : réponse citée pour q1, réponse (à tort) pour q2."""

    name = "fake"

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.calls = 0

    def chat(self, system, user, schema):
        self.calls += 1
        if self.fail_on and self.fail_on in user:
            raise RuntimeError("panne réseau")
        cites = ["R2112-1"] if "Seuil écrit" in user else ["R2191-7"]
        body = {"refus": False, "reponse": "Réponse.", "citations": cites, "motif_refus": ""}
        return LLMResult(json.dumps(body), self.name, 10.0, 100, 10)


class JudgeLLM:
    name = "judge"

    def chat(self, system, user, schema):
        return LLMResult(json.dumps({"verdict": "correcte", "justification": "ok"}), self.name, 5.0, 50, 5)


def row(id_, answerable, refused, top, citations=(), verdict=None, split="dev", no_valid=False):
    return {
        "id": id_,
        "split": split,
        "answerable": answerable,
        "refused": refused,
        "refusal_reason": "modele" if refused else "",
        "citations": list(citations),
        "top_score": top,
        "no_valid_source": no_valid,
        "llm_latency_ms": 10.0,
        "model": "m",
        "judge": {"verdict": verdict} if verdict else None,
    }


def test_generate_writes_and_resumes(tmp_path):
    out = tmp_path / "answers.jsonl"
    prompt = load_prompt("answer_v1")
    llm = ScriptedLLM(fail_on="Impôt")
    rows = generate([Q_OK, Q_NO], PASSAGES, llm, prompt, out)
    assert [r["id"] for r in rows] == ["q1"]  # q2 en erreur, pas enregistrée
    rows = generate([Q_OK, Q_NO], PASSAGES, ScriptedLLM(), prompt, out)
    assert sorted(r["id"] for r in rows) == ["q1", "q2"]
    saved = read_jsonl(out)
    assert len(saved) == 2 and saved[0]["citations"] == ["R2112-1"] and saved[0]["split"] == "dev"


def test_judge_only_answered_answerable_questions():
    rows = [
        row("q1", True, False, 0.9, ["R2112-1"]),
        row("q2", False, False, 0.001),
        row("q1", True, True, 0.9),
    ]
    rows[0]["answer"] = rows[1]["answer"] = rows[2]["answer"] = "x"
    n = judge_rows(rows, QUESTIONS, JudgeLLM(), load_prompt("judge_v1"))
    assert n == 1 and rows[0]["judge"]["verdict"] == "correcte"
    assert rows[1].get("judge") is None and rows[2].get("judge") is None
    assert judge_rows(rows, QUESTIONS, JudgeLLM(), load_prompt("judge_v1")) == 0  # déjà jugé


def test_threshold_turns_low_scores_into_refusals():
    r = row("q2", False, False, 0.001, ["R2191-7"])
    t = apply_threshold(r, 0.01)
    assert t["refused"] and t["refusal_reason"] == "score_insuffisant" and t["citations"] == []
    assert apply_threshold(r, None) is r
    assert apply_threshold(row("q1", True, False, 0.9), 0.01)["refused"] is False


def test_outcomes():
    ok = question_outcome(row("q1", True, False, 0.9, ["R2112-1"], "correcte"), Q_OK)
    assert ok == {
        "decision_ok": 1.0,
        "unjustified_refusal": 0.0,
        "cited_expected": 1.0,
        "no_valid_source": 0.0,
        "correct": 1.0,
        "correct_or_partial": 1.0,
    }
    refused = question_outcome(row("q1", True, True, 0.9), Q_OK)
    assert refused["unjustified_refusal"] == 1.0 and refused["correct"] == 0.0
    unjudged = question_outcome(row("q1", True, False, 0.9, ["R2112-1"]), Q_OK)
    assert "correct" not in unjudged  # pas encore jugée : exclue du taux de réponses correctes
    wrong_answer = question_outcome(row("q2", False, False, 0.001, ["R2191-7"]), Q_NO)
    assert wrong_answer == {"decision_ok": 0.0, "justified_refusal": 0.0}


def test_summary_and_calibration():
    rows = [row("q1", True, False, 0.9, ["R2112-1"], "correcte"), row("q2", False, False, 0.001, ["R2191-7"])]
    s = summarize_model(rows, QUESTIONS, "dev", None)
    assert s["decision_ok"]["mean"] == 0.5 and s["justified_refusal"]["mean"] == 0.0
    s2 = summarize_model(rows, QUESTIONS, "dev", 0.01)
    assert s2["decision_ok"]["mean"] == 1.0 and s2["refused_by_threshold"] == 1
    res = calibrate({"m": rows}, QUESTIONS, [0.0, 0.01, 0.95])
    assert res["best"] == 0.01  # 0.95 refuserait aussi q1


def test_agreement_and_kappa():
    perfect = agreement([("correcte", "correcte"), ("fausse", "fausse")])
    assert perfect["agreement"] == 1.0 and perfect["kappa"] == pytest.approx(1.0)
    half = agreement([("correcte", "correcte"), ("correcte", "fausse")])
    assert half["agreement"] == 0.5
    assert agreement([])["n"] == 0


def test_normalize_verdict_accepts_free_text():
    assert normalize_verdict("Correct") == "correcte"
    assert normalize_verdict("partielle, manque la date") == "partielle"
    assert normalize_verdict("surement correct, un peu different") == "correcte"
    assert normalize_verdict("faux") == "fausse"
    assert normalize_verdict("  ") == ""
