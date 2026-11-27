"""Run the RAG baseline over a split (DEV 15 or TEST 50) and score it.

    EVAL_SPLIT=dev uv run --env-file .env python src/research_agent/run_eval.py
    EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_eval.py

Reads dataset/{split}.jsonl, answers each question with rag.answer(), scores
citation precision/recall + required-fact coverage, and writes:
    dataset/results/rag-{split}-results.jsonl  - one record per question
    dataset/results/rag-{split}-summary.json  - aggregate metrics

TEST 50 runs ONCE, at the end, for the final report — never tune on it.
TEST 50 is 100 LLM calls (answer + judge per question), ~1 hour. If a run is
interrupted, resume it without redoing finished questions:
    RESUME=1 EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_eval.py

LangSmith tracing comes from rag.py (@traceable) when
LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set.

A failed judge call is recorded separately (judge_error on the row,
fact_coverage null) — it is never scored as the agent supporting zero
facts. To retry a judge-error row, delete it from the results file and
resume, same as for a failed question.
"""

import json
import os
from pathlib import Path

import rag
import scoring

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "dataset" / "results"

SPLIT = os.environ.get("EVAL_SPLIT", "dev")
RESUME = os.environ.get("RESUME", "0") == "1"


def main() -> None:
    split_path = REPO_ROOT / "dataset" / f"{SPLIT}.jsonl"
    if not split_path.exists():
        raise SystemExit(
            f"split file not found: {split_path} "
            "(expected dataset/dev.jsonl or dataset/test.jsonl)"
        )
    records = [
        json.loads(line)
        for line in split_path.read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]
    index = rag.RagIndex()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"rag-{SPLIT}-results.jsonl"
    summary_path = RESULTS_DIR / f"rag-{SPLIT}-summary.json"

    done_ids = set()
    if RESUME and out_path.exists():
        done_ids = {
            json.loads(line)["id"]
            for line in open(out_path, encoding="utf-8")
            if line.strip()
        }
    questions = [r for r in records if r["id"] not in done_ids]
    mode = "a" if RESUME and done_ids else "w"
    print(
        f"{SPLIT.upper()} questions: {len(questions)}"
        + (f" (resuming, {len(done_ids)} already done)" if done_ids else "")
    )

    rows = []
    # Append each row as its question finishes (and flush), so a crash or
    # 429 mid-run keeps the completed questions instead of losing the run.
    with open(out_path, mode, encoding="utf-8") as f_out:
        for rec in questions:
            print(f"[{rec['id']}] {rec['question'][:80]}...", flush=True)
            try:
                out = rag.answer(rec["question"], index)
                cp = scoring.citation_pr(out["cited_papers"], rec["supporting_papers"])
                retr_recall = len(
                    set(out["retrieved_papers"]) & set(rec["supporting_papers"])
                ) / max(len(rec["supporting_papers"]), 1)
                judged = scoring.judge_facts(rec, out["answer"])
                fact_cov = sum(judged) / len(judged) if judged else 0.0
                row = {
                    "id": rec["id"],
                    "question": rec["question"],
                    "answer": out["answer"],
                    **cp,
                    "facts_supported": sum(judged),
                    "facts_total": len(judged),
                    "fact_coverage": round(fact_cov, 3),
                    "retrieval_recall": round(retr_recall, 3),
                    "latency_s": out["latency_s"],
                    "total_tokens": out["total_tokens"],
                    "model": out["model"],
                    "error": None,
                    "judge_error": None,
                }
            except scoring.JudgeError as e:
                # The answer exists and is scored for citations/retrieval,
                # but the judge failed — record that separately, never as 0.
                print(f"  JUDGE FAILED: {e}", flush=True)
                row = {
                    "id": rec["id"],
                    "question": rec["question"],
                    "answer": out["answer"],
                    **cp,
                    "facts_supported": None,
                    "facts_total": len(rec["required_facts"]),
                    "fact_coverage": None,
                    "retrieval_recall": round(retr_recall, 3),
                    "latency_s": out["latency_s"],
                    "total_tokens": out["total_tokens"],
                    "model": out["model"],
                    "error": None,
                    "judge_error": str(e),
                }
            except Exception as e:  # noqa: BLE001 - record the failure, keep going
                print(f"  ERROR: {e}", flush=True)
                row = {
                    "id": rec["id"],
                    "question": rec["question"],
                    "answer": "",
                    "citation_precision": 0.0,
                    "citation_recall": 0.0,
                    "cited": [],
                    "supporting": sorted(rec["supporting_papers"]),
                    "facts_supported": 0,
                    "facts_total": len(rec["required_facts"]),
                    "fact_coverage": 0.0,
                    "retrieval_recall": 0.0,
                    "latency_s": 0.0,
                    "total_tokens": None,
                    "model": os.environ.get(
                        "RAG_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
                    ),
                    "error": str(e),
                    "judge_error": None,
                }
            rows.append(row)
            f_out.write(json.dumps(rows[-1]) + "\n")
            f_out.flush()
            facts_str = (
                f"{row['facts_supported']}/{row['facts_total']}"
                if row["facts_supported"] is not None
                else f"?/{row['facts_total']} (judge failed)"
            )
            print(
                f"  facts {facts_str}  cit P/R "
                f"{row['citation_precision']}/{row['citation_recall']}  "
                f"{row['latency_s']}s  {row['total_tokens']} tok"
                + (f"  ERROR: {row['error']}" if row["error"] else "")
                + (
                    f"  JUDGE_ERROR: {row['judge_error']}"
                    if row.get("judge_error")
                    else ""
                ),
                flush=True,
            )

    # Summary covers every row in the file, so a resumed run still reports
    # the full split, not just the questions run this time.
    all_rows = [
        json.loads(line) for line in open(out_path, encoding="utf-8") if line.strip()
    ]
    n = len(all_rows)
    ok = [r for r in all_rows if not r.get("error")]
    # Mean/pooled coverage count only questions the judge actually scored:
    # judge-error rows have fact_coverage null and are excluded, never 0.
    # (Rows from runs before this change have no judge_error key; .get()
    # treats them as judged, so old summaries are unaffected.)
    judged_rows = [
        r
        for r in all_rows
        if not r.get("judge_error") and r.get("fact_coverage") is not None
    ]
    n_judged = len(judged_rows)
    summary = {
        "system": "rag-baseline",
        "split": SPLIT,
        "n_questions": n,
        "n_errors": n - len(ok),
        "n_judge_errors": sum(1 for r in all_rows if r.get("judge_error")),
        "mean_fact_coverage": round(
            sum(r["fact_coverage"] for r in judged_rows) / n_judged, 3
        )
        if n_judged
        else 0.0,
        "pooled_fact_coverage": round(
            sum(r["facts_supported"] for r in judged_rows)
            / sum(r["facts_total"] for r in judged_rows),
            3,
        )
        if n_judged
        else 0.0,
        "mean_citation_precision": round(
            sum(r["citation_precision"] for r in all_rows) / n, 3
        )
        if n
        else 0.0,
        "mean_citation_recall": round(
            sum(r["citation_recall"] for r in all_rows) / n, 3
        )
        if n
        else 0.0,
        "mean_retrieval_recall": round(
            sum(r["retrieval_recall"] for r in all_rows) / n, 3
        )
        if n
        else 0.0,
        "mean_latency_s": round(sum(r["latency_s"] for r in all_rows) / n, 2)
        if n
        else 0.0,
        "total_tokens": sum(r["total_tokens"] or 0 for r in all_rows),
        "model": os.environ.get("RAG_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        "embed_model": os.environ.get("EMBED_MODEL", "BAAI/bge-m3"),
        "top_k": int(os.environ.get("RAG_TOP_K", "8")),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
