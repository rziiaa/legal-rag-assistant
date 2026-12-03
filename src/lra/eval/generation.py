"""Évaluation des réponses générées : recherche une fois, génération par modèle, juge, rapport.

Les étapes sont séparées pour que tous les modèles reçoivent exactement les mêmes articles, et pour
libérer la carte graphique pendant la génération :

    # 1. Recherche (hybride + reranking, 5 articles) pour les 60 questions, enregistrée sur disque
    python -m lra.eval.generation retrieve

    # 2. Génération par modèle, sans seuil (le seuil est simulé ensuite) ; reprise possible
    python -m lra.eval.generation generate --passages eval/runs/passages_XXX.json --llm qwen3:4b

    # 3. Juge automatique sur les réponses données aux questions qui ont une réponse
    python -m lra.eval.generation judge --answers eval/runs/answers_qwen3-4b_XXX.jsonl

    # 4. Seuil de refus calibré sur dev, puis rapport sur test
    python -m lra.eval.generation calibrate --answers eval/runs/answers_*.jsonl
    python -m lra.eval.generation report --answers eval/runs/answers_*.jsonl --threshold 0.02

    # 5. Contrôle humain du juge : export de 20 réponses, puis taux d'accord
    python -m lra.eval.generation review --answers eval/runs/answers_*.jsonl
    python -m lra.eval.generation agreement --review eval/runs/review_XXX.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

from lra.eval.metrics import bootstrap_ci, expected_of
from lra.eval.retrieval import REPO, git_commit, load_questions
from lra.generation.prompt import Passage, load_prompt

RUNS = REPO / "eval" / "runs"
TOP_K = 5
VERDICTS = ("correcte", "partielle", "fausse")
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "justification": {"type": "string"},
    },
    "required": ["verdict", "justification"],
    "additionalProperties": False,
}


def stamp() -> str:
    return dt.datetime.now(dt.UTC).astimezone().strftime("%Y%m%d-%H%M%S")


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", name).strip("-")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def expand(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) or [pattern]
        files += [Path(m) for m in matches]
    return files


# ---------------------------------------------------------------- 1. recherche


def cmd_retrieve(a: argparse.Namespace) -> int:
    import psycopg

    from lra.config import database_url
    from lra.embeddings.models import SentenceTransformerEncoder
    from lra.retrieval import hybrid
    from lra.retrieval.keyword import corpus_date
    from lra.retrieval.rerank import CANDIDATES, CrossEncoderScorer, rerank

    questions = load_questions(a.questions, "all")
    encoder = SentenceTransformerEncoder(a.config, device=a.device)
    scorer = CrossEncoderScorer(device=a.device)
    out: dict = {"config": a.config, "method": "hybrid+rerank", "top_k": TOP_K, "git_commit": git_commit()}
    rows = []
    with psycopg.connect(database_url()) as conn:
        out["corpus_date"] = corpus_date(conn)
        for q in questions:
            as_of = q.get("as_of") or out["corpus_date"]
            cands = hybrid.search(conn, encoder, q["question"], CANDIDATES, as_of)
            ranked = rerank(q["question"], cands, scorer, TOP_K)
            rows.append(
                {
                    "id": q["id"],
                    "as_of": as_of,
                    "top_score": ranked[0].rerank_score if ranked else None,
                    "passages": [
                        {
                            "num": r.fused.hit.num,
                            "path": r.fused.hit.path,
                            "text": r.fused.hit.text,
                            "date_debut": r.fused.hit.date_debut,
                            "date_fin": r.fused.hit.date_fin,
                            "rerank_score": r.rerank_score,
                        }
                        for r in ranked
                    ],
                }
            )
    out["questions"] = rows
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"passages_{stamp()}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Passages ecrits dans {path}")
    return 0


# -------------------------------------------------------------- 2. génération


def generate(questions: list[dict], passages_file: dict, llm, prompt, out_path: Path) -> list[dict]:
    """Génère les réponses ; reprend là où un précédent lancement s'est arrêté."""
    from lra.generation.answer import answer_question

    done = {r["id"]: r for r in read_jsonl(out_path)}
    by_id = {r["id"]: r for r in passages_file["questions"]}
    rows = list(done.values())
    for q in questions:
        if q["id"] in done:
            continue
        item = by_id[q["id"]]
        passages = [
            Passage(p["num"], p["path"], p["text"], p["date_debut"], p["date_fin"]) for p in item["passages"]
        ]
        try:
            ans = asdict(answer_question(q["question"], passages, llm, prompt, item["top_score"], None))
            error = ""
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:  # réseau ou API : on continue
            ans, error = None, f"{type(exc).__name__}: {exc}"
        if ans is None:
            print(f"{q['id']} : erreur, sera retente au prochain lancement ({error[:120]})", flush=True)
            continue
        ans.update(
            {"id": q["id"], "split": q["split"], "category": q["category"], "answerable": q["answerable"]}
        )
        rows.append(ans)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ans, ensure_ascii=False) + "\n")
        print(f"{q['id']} : {'refus' if ans['refused'] else 'reponse'} ({ans['refusal_reason']})", flush=True)
    return rows


def cmd_generate(a: argparse.Namespace) -> int:
    from lra.generation.llm import make_llm

    passages_file = json.loads(a.passages.read_text(encoding="utf-8"))
    questions = load_questions(a.questions, "all")
    out = a.out or RUNS / f"answers_{slug(a.llm)}_{a.passages.stem.removeprefix('passages_')}.jsonl"
    rows = generate(questions, passages_file, make_llm(a.llm), load_prompt(a.prompt), out)
    missing = len(questions) - len(rows)
    print(f"\n{len(rows)} reponses dans {out}" + (f" ; {missing} a relancer" if missing else ""))
    return 0 if not missing else 1


# --------------------------------------------------------------------- 3. juge


def judge_message(q: dict, answer: str) -> str:
    extraits = "\n".join(f"- {e['num']} : {e['excerpt']}" for e in q.get("evidence", []))
    return (
        f"Question : {q['question']}\n\nRéponse de référence : {q['reference_answer']}\n\n"
        f"Extraits du Code :\n{extraits}\n\nRéponse de l'assistant : {answer}"
    )


def judge_rows(rows: list[dict], questions: dict[str, dict], llm, prompt) -> int:
    """Ajoute un verdict aux réponses données à des questions qui ont une réponse. Renvoie le nombre jugé."""
    n = 0
    for r in rows:
        if r.get("judge") or r["refused"] or not r["answerable"]:
            continue
        try:
            res = llm.chat(prompt.text, judge_message(questions[r["id"]], r["answer"]), JUDGE_SCHEMA)
            data = json.loads(res.content)
            verdict = data["verdict"] if data.get("verdict") in VERDICTS else "invalide"
            r["judge"] = {
                "verdict": verdict,
                "justification": str(data.get("justification", "")),
                "model": llm.name,
                "prompt_version": prompt.version,
            }
            n += 1
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:  # sans verdict : à rejuger
            print(f"{r['id']} : juge en erreur ({type(exc).__name__}), a relancer", flush=True)
    return n


def cmd_judge(a: argparse.Namespace) -> int:
    from lra.generation.llm import make_llm

    questions = {q["id"]: q for q in load_questions(a.questions, "all")}
    llm, prompt = make_llm(a.judge), load_prompt(a.prompt)
    for path in expand(a.answers):
        rows = read_jsonl(path)
        n = judge_rows(rows, questions, llm, prompt)
        write_jsonl(path, rows)
        print(f"{path.name} : {n} reponses jugees")
    return 0


# ------------------------------------------------------- 4. seuil et rapport


def apply_threshold(row: dict, threshold: float | None) -> dict:
    """Simule le refus avant le modèle : sous le seuil, la réponse est remplacée par un refus."""
    if threshold is None or row["refused"] or row["top_score"] is None or row["top_score"] >= threshold:
        return row
    return {**row, "refused": True, "refusal_reason": "score_insuffisant", "citations": [], "judge": None}


def question_outcome(row: dict, q: dict) -> dict:
    expected, _ = expected_of(q)
    answered = not row["refused"]
    out = {"decision_ok": float(answered == q["answerable"])}
    if q["answerable"]:
        verdict = (row.get("judge") or {}).get("verdict")
        out["unjustified_refusal"] = float(not answered)
        out["cited_expected"] = float(answered and any(c in expected for c in row["citations"]))
        out["no_valid_source"] = float(answered and row["no_valid_source"])
        if not answered or verdict:
            out["correct"] = float(answered and verdict == "correcte")
            out["correct_or_partial"] = float(answered and verdict in ("correcte", "partielle"))
    else:
        out["justified_refusal"] = float(not answered)
    return out


METRICS = [
    ("correct", "Réponse correcte"),
    ("correct_or_partial", "Correcte ou partielle"),
    ("cited_expected", "Cite l'article attendu"),
    ("no_valid_source", "Réponse sans source valide"),
    ("unjustified_refusal", "Refus injustifié"),
    ("justified_refusal", "Refus justifié"),
    ("decision_ok", "Bonne décision répondre/refuser"),
]


def summarize_model(
    rows: list[dict], questions: dict[str, dict], split: str, threshold: float | None
) -> dict:
    rows = [apply_threshold(r, threshold) for r in rows if split == "all" or r["split"] == split]
    outcomes = [question_outcome(r, questions[r["id"]]) for r in rows]
    s: dict = {"n": len(rows)}
    for key, _ in METRICS:
        values = [o[key] for o in outcomes if key in o]
        mean, lo, hi = bootstrap_ci(values)
        s[key] = {"mean": mean, "ci95": [lo, hi], "n": len(values)}
    lat = sorted(r["llm_latency_ms"] for r in rows if r.get("llm_latency_ms") is not None)
    s["latency_ms_median"] = lat[len(lat) // 2] if lat else None
    s["invalid_outputs"] = sum(r["refusal_reason"] == "sortie_invalide" for r in rows)
    s["refused_by_threshold"] = sum(r["refusal_reason"] == "score_insuffisant" for r in rows)
    return s


def calibrate(
    rows_by_model: dict[str, list[dict]], questions: dict[str, dict], candidates: list[float]
) -> dict:
    """Choisit sur dev le seuil qui maximise les bonnes décisions, en moyenne sur tous les modèles."""
    results = {}
    for t in candidates:
        scores = [
            summarize_model(rows, questions, "dev", t)["decision_ok"]["mean"]
            for rows in rows_by_model.values()
        ]
        results[t] = sum(scores) / len(scores)
    best = max(results, key=lambda t: (round(results[t], 9), -t))  # à égalité, le seuil le plus bas
    return {"best": best, "by_threshold": results}


def fmt(m: dict) -> str:
    if m["n"] == 0 or m["mean"] != m["mean"]:
        return "n/d"
    lo, hi = m["ci95"]
    return f"{m['mean']:.2f} [{lo:.2f}-{hi:.2f}]"


def to_markdown(summary: dict, split: str, threshold: float | None, meta: dict) -> str:
    seuil = f"seuil de refus {threshold}" if threshold is not None else "sans seuil de refus"
    lines = [
        f"# Réponses générées : split {split}, {seuil}",
        "",
        f"Commit : {meta.get('git_commit')}. Moyennes avec intervalle de confiance à 95 % (bootstrap).",
        "",
        "| Modèle | " + " | ".join(label for _, label in METRICS) + " | Latence médiane (ms) |",
        "| --- | " + " | ".join("---" for _ in METRICS) + " | --- |",
    ]
    for model, s in summary.items():
        lat = f"{s['latency_ms_median']:.0f}" if s["latency_ms_median"] else "n/d"
        lines.append(f"| {model} | " + " | ".join(fmt(s[k]) for k, _ in METRICS) + f" | {lat} |")
    return "\n".join(lines) + "\n"


def load_answers(patterns: list[str]) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = {}
    for path in expand(patterns):
        rows = read_jsonl(path)
        if rows:
            by_model.setdefault(rows[0]["model"], []).extend(rows)
    return by_model


def cmd_calibrate(a: argparse.Namespace) -> int:
    questions = {q["id"]: q for q in load_questions(a.questions, "all")}
    candidates = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
    res = calibrate(load_answers(a.answers), questions, candidates)
    for t, v in res["by_threshold"].items():
        print(f"seuil {t:<6} bonnes decisions (dev, moyenne des modeles) : {v:.3f}")
    print(f"\nSeuil retenu : {res['best']}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    questions = {q["id"]: q for q in load_questions(a.questions, "all")}
    by_model = load_answers(a.answers)
    summary = {m: summarize_model(rows, questions, a.split, a.threshold) for m, rows in by_model.items()}
    # request_only : la latence ne compte que la requête utile, sans les pauses de débit (correctif du
    # jalon 6). Les rapports antérieurs n'ont pas ce champ.
    meta = {
        "git_commit": git_commit(),
        "split": a.split,
        "threshold": a.threshold,
        "latency_scope": "request_only",
    }
    md = to_markdown(summary, a.split, a.threshold, meta)
    base = RUNS / f"generation_{stamp()}_{a.split}"
    base.with_suffix(".json").write_text(
        json.dumps({**meta, "summary": summary}, ensure_ascii=False, indent=2), "utf-8"
    )
    base.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md + f"\nResultats ecrits dans {base}.json et .md")
    return 0


# ------------------------------------------------------ 5. contrôle humain


def cmd_review(a: argparse.Namespace) -> int:
    questions = {q["id"]: q for q in load_questions(a.questions, "all")}
    judged = [(m, r) for m, rows in load_answers(a.answers).items() for r in rows if r.get("judge")]
    sample = random.Random(20261108).sample(judged, min(a.n, len(judged)))
    path = RUNS / f"review_{stamp()}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig et ';' : lisible dans Excel
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "id",
                "modele",
                "question",
                "reponse_reference",
                "reponse_assistant",
                "verdict_juge",
                "verdict_humain",
            ]
        )
        for m, r in sample:
            q = questions[r["id"]]
            w.writerow(
                [r["id"], m, q["question"], q["reference_answer"], r["answer"], r["judge"]["verdict"], ""]
            )
    print(f"{len(sample)} reponses a verifier dans {path}")
    print("Remplis la colonne verdict_humain avec : correcte, partielle ou fausse.")
    return 0


def normalize_verdict(text: str) -> str:
    """'Correct', 'partielle, manque la date'... -> 'correcte' / 'partielle' / 'fausse' ('' si vide)."""
    s = text.strip().lower()
    for label in ("partiel", "faux", "fausse", "correct"):
        if label in s:
            return {"partiel": "partielle", "faux": "fausse", "fausse": "fausse", "correct": "correcte"}[
                label
            ]
    return s


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Accord brut et kappa de Cohen entre le juge et l'humain."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan")}
    po = sum(j == h for j, h in pairs) / n
    labels = {j for j, _ in pairs} | {h for _, h in pairs}
    pe = sum((sum(j == lab for j, _ in pairs) / n) * (sum(h == lab for _, h in pairs) / n) for lab in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"n": n, "agreement": po, "kappa": kappa}


def cmd_agreement(a: argparse.Namespace) -> int:
    with a.review.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    pairs = [(normalize_verdict(r["verdict_juge"]), normalize_verdict(r["verdict_humain"])) for r in rows]
    rows = [r for r, (_, h) in zip(rows, pairs, strict=True) if h]
    pairs = [(j, h) for j, h in pairs if h]
    res = agreement(pairs)
    print(json.dumps(res, indent=2))
    for (j, h), r in zip(pairs, rows, strict=True):
        if j != h:
            print(f"desaccord {r['id']} ({r['modele']}) : juge={j}, humain={h}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--questions", type=Path, default=REPO / "eval" / "questions.jsonl")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("retrieve")
    r.add_argument("--config", default="bge-m3")
    r.add_argument("--device", default=None)

    g = sub.add_parser("generate")
    g.add_argument("--passages", type=Path, required=True)
    g.add_argument("--llm", required=True)
    g.add_argument("--prompt", default="answer_v1")
    g.add_argument("--out", type=Path, default=None)

    j = sub.add_parser("judge")
    j.add_argument("--answers", nargs="+", required=True)
    j.add_argument("--judge", default="groq:openai/gpt-oss-120b")
    j.add_argument("--prompt", default="judge_v1")

    c = sub.add_parser("calibrate")
    c.add_argument("--answers", nargs="+", required=True)

    rp = sub.add_parser("report")
    rp.add_argument("--answers", nargs="+", required=True)
    rp.add_argument("--split", choices=["dev", "test", "all"], default="test")
    rp.add_argument("--threshold", type=float, default=None)

    rv = sub.add_parser("review")
    rv.add_argument("--answers", nargs="+", required=True)
    rv.add_argument("--n", type=int, default=20)

    ag = sub.add_parser("agreement")
    ag.add_argument("--review", type=Path, required=True)

    a = p.parse_args()
    return {
        "retrieve": cmd_retrieve,
        "generate": cmd_generate,
        "judge": cmd_judge,
        "calibrate": cmd_calibrate,
        "report": cmd_report,
        "review": cmd_review,
        "agreement": cmd_agreement,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
