"""Re-judge the agent questions that missed facts, and print WHICH
required facts failed plus the agent's answer, so each miss can be
adjudicated (judge error vs retrieval miss vs reasoning miss).

    uv run --env-file .env python src/research_agent/inspect_misses.py
    EVAL_SPLIT=test uv run --env-file .env python src/research_agent/inspect_misses.py

Reads dataset/{split}.jsonl and dataset/results/agent-{split}-results.jsonl
(split from EVAL_SPLIT, default dev). Only re-judges questions with
fact_coverage < 1.0 (4 API calls for the DEV run, 19 for TEST). Writes a
readable report to dataset/results/agent-{split}-misses.md. Error rows
(infra failures, e.g. q027's recursion loop) are skipped, not re-judged.

Note: the judge is an LLM call, so a fresh verdict can disagree with the
verdict recorded during the run. Disagreements are flagged in the report
— they are themselves a finding (judge instability), not a bug in this
script. The verdicts recorded during the run (and in LangSmith
judge_facts traces) are the ones that produced the reported coverage.
"""

import json
import os
from pathlib import Path

import scoring

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "dataset" / "results"
SPLIT = os.environ.get("EVAL_SPLIT", "dev")


def main() -> None:
    records = {
        json.loads(line)["id"]: json.loads(line)
        for line in open(REPO_ROOT / "dataset" / f"{SPLIT}.jsonl")
        .read()
        .strip()
        .splitlines()
    }
    rows = [
        json.loads(line)
        for line in open(RESULTS_DIR / f"agent-{SPLIT}-results.jsonl")
        .read()
        .strip()
        .splitlines()
    ]
    imperfect = [r for r in rows if r["fact_coverage"] < 1.0]
    print(f"Imperfect questions: {len(imperfect)} of {len(rows)}")

    report = [f"# Agent {SPLIT.upper()} misses — per-fact inspection\n"]
    for row in imperfect:
        rec = records[row["id"]]
        if row.get("error"):
            print(
                f"\n[{row['id']}] skipped (infra failure, not re-judged): {row['error'][:100]}"
            )
            report.append(f"## {row['id']} — skipped, infra failure (not re-judged)\n")
            report.append(f"Error: {row['error']}\n")
            continue
        try:
            judged = scoring.judge_facts(rec, row["answer"])
        except scoring.JudgeError as e:
            # A judge failure is not a miss — skip it, don't score it 0.
            print(f"\n[{row['id']}] skipped (judge failed, not re-judged): {e}")
            report.append(f"## {row['id']} — skipped, judge error (not re-judged)\n")
            report.append(f"Judge error: {e}\n")
            continue
        recorded = f"{row['facts_supported']}/{row['facts_total']}"
        fresh = f"{sum(judged)}/{len(judged)}"
        agree = (
            "agrees"
            if sum(judged) == row["facts_supported"]
            else "DISAGREES with recorded"
        )
        print(f"\n[{row['id']}] recorded {recorded}, fresh re-judge {fresh} ({agree})")
        report.append(
            f"## {row['id']} — recorded {recorded}, fresh re-judge {fresh} ({agree})\n"
        )
        report.append(f"Question: {rec['question']}\n")
        for i, (fact, ok) in enumerate(zip(rec["required_facts"], judged)):
            status = "SUPPORTED" if ok else "MISSED"
            print(f"  [{status}] {fact}")
            report.append(f"- [{status}] {fact}")
        report.append(f"\nAgent answer:\n\n```\n{row['answer']}\n```\n")

    out_path = RESULTS_DIR / f"agent-{SPLIT}-misses.md"
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to {out_path}")


if __name__ == "__main__":
    main()
