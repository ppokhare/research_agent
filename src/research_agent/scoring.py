"""Scoring for the frozen eval set.

- Citation precision/recall: cited arXiv IDs vs the record's supporting_papers.
- Fact coverage: an LLM judge checks each required_fact against the answer,
  using the gold answer + evidence passages as reference. One judge call per
  question (all its facts in one prompt), not one call per fact.
- Retrieval recall: supporting papers present in the retrieved top-k.

Score on required_facts, never on verbatim gold match.
"""

import json
import os

from langsmith import traceable
from openai import OpenAI

RAG_MODEL = os.environ.get("RAG_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")

JUDGE_PROMPT = """You are grading an answer against a checklist of required facts. For each fact, say whether the answer supports it. Wording does not matter — only whether the fact is present and correct. If the answer correctly says the papers do not establish something, and the fact is exactly that absence of evidence, count it as supported.

Question: {question}

Gold reference answer: {gold}

Required facts:
{facts}

Evidence passages (verbatim quotes from the papers):
{evidence}

Candidate answer:
{answer}

Reply with JSON only, one object per fact in order:
{{"results": [{{"fact": 1, "supported": true}}, ...]}}
"""


class JudgeError(Exception):
    """The judge call failed or returned an unusable verdict."""


def citation_pr(cited: list[str], supporting: list[str]) -> dict:
    cited, supporting = set(cited), set(supporting)
    tp = len(cited & supporting)
    precision = tp / len(cited) if cited else 0.0
    recall = tp / len(supporting) if supporting else 0.0
    return {
        "citation_precision": round(precision, 3),
        "citation_recall": round(recall, 3),
        "cited": sorted(cited),
        "supporting": sorted(supporting),
    }


def _judge_client() -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )


def _parse_judge_response(text: str, n_facts: int) -> list[bool]:
    """Parse the judge's JSON and validate it strictly.

    Returns verdicts ordered by fact id (1..n). Raises JudgeError if the
    response is not JSON, has the wrong shape, wrong fact IDs, or
    non-boolean verdicts. Note: bool("false") is True in Python, so a
    string verdict must never be coerced — it is a schema violation.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        idx = text.find("{")
        if idx < 0:
            raise JudgeError(f"judge response contains no JSON object: {text[:200]!r}")
        try:
            data, _ = json.JSONDecoder().raw_decode(text[idx:])
        except json.JSONDecodeError as e:
            raise JudgeError(f"judge response is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise JudgeError(f"judge response is not a JSON object: {str(data)[:200]!r}")
    results = data.get("results")
    if not isinstance(results, list):
        raise JudgeError(f"judge 'results' is not a list: {str(results)[:200]!r}")
    if len(results) != n_facts:
        raise JudgeError(f"judge returned {len(results)} results, expected {n_facts}")
    verdicts: dict[int, bool] = {}
    for item in results:
        if not isinstance(item, dict):
            raise JudgeError(f"judge result is not an object: {item!r}")
        fact = item.get("fact")
        supported = item.get("supported")
        if not isinstance(fact, int) or isinstance(fact, bool):
            raise JudgeError(f"judge result has a non-integer fact id: {item!r}")
        if not isinstance(supported, bool):
            raise JudgeError(
                f"judge result for fact {fact} has a non-boolean verdict: {supported!r} "
                '(a string like "false" is truthy in Python — it must be a JSON boolean)'
            )
        if fact in verdicts:
            raise JudgeError(f"judge returned fact {fact} twice")
        verdicts[fact] = supported
    if set(verdicts) != set(range(1, n_facts + 1)):
        raise JudgeError(f"judge fact ids {sorted(verdicts)} != 1..{n_facts}")
    return [verdicts[i] for i in range(1, n_facts + 1)]


@traceable(name="judge_facts", run_type="chain")
def judge_facts(record: dict, answer: str) -> list[bool]:
    """Return one True/False per required_fact, ordered by fact id.

    Raises JudgeError on any judge failure (API error, timeout,
    unparseable response, schema violation). Callers must record that
    separately — a failed judge call is NOT the agent scoring zero.
    """
    facts = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(record["required_facts"]))
    evidence = "\n".join(
        f'- [{e["paper_id"]} {e["section"]}] "{e["verbatim_quote"]}"'
        for e in record["evidence_passages"]
    )
    prompt = JUDGE_PROMPT.format(
        question=record["question"],
        gold=record["gold_answer"],
        facts=facts,
        evidence=evidence,
        answer=answer,
    )
    try:
        resp = _judge_client().chat.completions.create(
            model=RAG_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        text = resp.choices[0].message.content or ""
    except Exception as e:
        raise JudgeError(f"judge call failed for {record['id']}: {e}") from e
    return _parse_judge_response(text, len(record["required_facts"]))
