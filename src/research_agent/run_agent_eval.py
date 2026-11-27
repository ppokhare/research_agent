"""Run the deep agent over a split (DEV 15 or TEST 50) and score it with the
SAME scorer as the RAG baseline (scoring.py), so the head-to-head is
apples-to-apples.

    EVAL_SPLIT=dev uv run --env-file .env python src/research_agent/run_agent_eval.py
    EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_agent_eval.py

Reads dataset/{split}.jsonl and writes:
    dataset/results/agent-{split}-results.jsonl - one record per question
    dataset/results/agent-{split}-summary.json  - aggregate metrics (same keys
        as rag-{split}-summary.json, plus mean_tool_calls)

TEST 50 runs ONCE, at the end, for the final report — never tune on it.
Check the OpenRouter daily budget first (GET https://openrouter.ai/api/v1/key):
the agent makes ~10 LLM calls per question, so TEST 50 is ~500 calls and
~1.5-2 hours. If a run is interrupted, resume it without redoing finished
questions:
    RESUME=1 EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_agent_eval.py

LangSmith tracing comes from the agent (langchain) when
LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set.

A failed judge call is recorded separately (judge_error on the row,
fact_coverage null) — it is never scored as the agent supporting zero
facts. To retry a judge-error row, delete it from the results file and
resume, same as for a failed question.
"""

import json
import os
import time
from pathlib import Path

import rag
import scoring
from agent import build_agent
from langchain_core.messages import HumanMessage

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "dataset" / "results"

RECURSION_LIMIT = int(os.environ.get("AGENT_RECURSION_LIMIT", "60"))
MAX_QUESTIONS = int(os.environ.get("AGENT_MAX_QUESTIONS", "0"))  # 0 = all
SPLIT = os.environ.get("EVAL_SPLIT", "dev")
RESUME = os.environ.get("RESUME", "0") == "1"


def _final_answer(result: dict) -> str:
    """Last non-empty AI message in the run, as plain text."""
    for m in reversed(result.get("messages", [])):
        if m.type != "ai":
            continue
        content = m.content
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            texts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            joined = "\n".join(t for t in texts if t.strip())
            if joined.strip():
                return joined
    return ""


def _count_tool_calls(result: dict) -> int:
    n = 0
    for m in result.get("messages", []):
        calls = getattr(m, "tool_calls", None)
        if calls:
            n += len(calls)
    return n


def _sum_tokens(result: dict):
    total = 0
    seen = False
    for m in result.get("messages", []):
        usage = getattr(m, "usage_metadata", None)
        if usage:
            seen = True
            total += (usage.get("input_tokens") or 0) + (
                usage.get("output_tokens") or 0
            )
    return total if seen else None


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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"agent-{SPLIT}-results.jsonl"
    summary_path = RESULTS_DIR / f"agent-{SPLIT}-summary.json"

    done_ids = set()
    if RESUME and out_path.exists():
        done_ids = {
            json.loads(line)["id"]
            for line in open(out_path, encoding="utf-8")
            if line.strip()
        }
    questions = [r for r in records if r["id"] not in done_ids]
    if MAX_QUESTIONS:
        questions = questions[:MAX_QUESTIONS]
    mode = "a" if RESUME and done_ids else "w"
    print(
        f"{SPLIT.upper()} questions: {len(questions)} "
        f"(recursion_limit={RECURSION_LIMIT}"
        + (f", resuming, {len(done_ids)} already done" if done_ids else "")
        + ")"
    )
    agent = build_agent()

    rows = []
    # Append each row as its question finishes (and flush), so a crash or
    # 429 mid-run keeps the completed questions instead of losing the run.
    with open(out_path, mode, encoding="utf-8") as f_out:
        for rec in questions:
            print(f"[{rec['id']}] {rec['question'][:80]}...", flush=True)
            t0 = time.time()
            answer, n_tools, tokens, error = "", 0, None, None
            try:
                result = agent.invoke(
                    {"messages": [HumanMessage(content=rec["question"])]},
                    config={"recursion_limit": RECURSION_LIMIT},
                )
                answer = _final_answer(result)
                n_tools = _count_tool_calls(result)
                tokens = _sum_tokens(result)
            except Exception as e:  # noqa: BLE001 - record the failure, keep going
                error = str(e)
                print(f"  ERROR: {e}", flush=True)
            latency = round(time.time() - t0, 2)
            judge_error = None
            if answer:
                cp = scoring.citation_pr(
                    rag.parse_cited_ids(answer), rec["supporting_papers"]
                )
                try:
                    judged = scoring.judge_facts(rec, answer)
                except scoring.JudgeError as e:
                    # The answer exists but the judge failed — record that
                    # separately, never as the agent scoring zero.
                    judge_error = str(e)
                    print(f"  JUDGE FAILED: {e}", flush=True)
                    judged = None
            else:
                cp = {
                    "citation_precision": 0.0,
                    "citation_recall": 0.0,
                    "cited": [],
                    "supporting": sorted(rec["supporting_papers"]),
                }
                judged = [False] * len(rec["required_facts"])
            if judged is None:
                facts_supported = None
                fact_cov = None
            else:
                facts_supported = sum(judged)
                fact_cov = sum(judged) / len(judged) if judged else 0.0
            rows.append(
                {
                    "id": rec["id"],
                    "question": rec["question"],
                    "answer": answer,
                    **cp,
                    "facts_supported": facts_supported,
                    "facts_total": len(rec["required_facts"]),
                    "fact_coverage": round(fact_cov, 3)
                    if fact_cov is not None
                    else None,
                    "n_tool_calls": n_tools,
                    "latency_s": latency,
                    "total_tokens": tokens,
                    "model": os.environ.get(
                        "AGENT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
                    ),
                    "error": error,
                    "judge_error": judge_error,
                }
            )
            f_out.write(json.dumps(rows[-1]) + "\n")
            f_out.flush()
            facts_str = (
                f"{facts_supported}/{len(rec['required_facts'])}"
                if facts_supported is not None
                else f"?/{len(rec['required_facts'])} (judge failed)"
            )
            print(
                f"  facts {facts_str}  cit P/R "
                f"{cp['citation_precision']}/{cp['citation_recall']}  "
                f"tools {n_tools}  {latency}s  {tokens} tok"
                + (f"  ERROR: {error}" if error else "")
                + (f"  JUDGE_ERROR: {judge_error}" if judge_error else ""),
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
        "system": "agent-deepagents",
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
        "mean_tool_calls": round(sum(r["n_tool_calls"] for r in all_rows) / n, 1)
        if n
        else 0.0,
        "mean_latency_s": round(sum(r["latency_s"] for r in all_rows) / n, 2)
        if n
        else 0.0,
        # Error rows record total_tokens null, so this total counts only
        # completed runs — see the README caveat on recorded vs true tokens.
        "total_tokens": sum(r["total_tokens"] or 0 for r in all_rows),
        "model": os.environ.get(
            "AGENT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"
        ),
        "embed_model": os.environ.get("EMBED_MODEL", "BAAI/bge-m3"),
        "recursion_limit": RECURSION_LIMIT,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
