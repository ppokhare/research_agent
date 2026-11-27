# Research Agent vs RAG on recent ML papers

Does this agent beat this RAG baseline on hard, multi-hop questions?
This repo builds both on the **same closed corpus of 100 arXiv papers**,
with the **same generator model** and the **same judge**, so the
comparison isolates agentic behaviour: planning, multiple searches,
per-paper verification, and sub-agent evidence gathering. The claim is
scoped to this baseline (top-8, single-pass, no reranker) on this frozen
benchmark — not to RAG in general.

## Results

Final head-to-head on the frozen TEST set (50):

|                                   | Agent (Deep Agents) | RAG baseline   | Difference   |
| --------------------------------- | ------------------- | -------------- | ------------ |
| Mean fact coverage (per question) | **0.838**           | 0.526          | **+0.312**   |
| Pooled fact coverage (all facts)  | 0.828 (130/157)     | 0.484 (76/157) | +0.344       |
| Citation precision (mean)         | 0.835               | 0.769          | +0.066       |
| Citation recall (mean)            | **0.903**           | 0.652          | **+0.251**   |
| Perfect questions                 | 31 / 50             | 11 / 50        | +20          |
| Zero-coverage questions           | 1                   | 7              |              |
| Mean latency                      | 88 s                | 43 s           | 2x slower    |
| Total tokens (recorded)           | 5,720,622           | 234,414        | 24x recorded |

First pass, before retries: agent mean coverage 0.808, pooled 0.803
(126/157), 30/50 perfect. The headline numbers above are after retrying
the 3 infrastructure-failed questions at recursion limit 100 — q047
cleared to 3/3, q013 to 1/2, q027 still 0/3. So the first-pass gap was
+0.282 (the same as the DEV gap); the retries widened it to +0.312. The
agent's wins are multi-hop synthesis: on questions that need pieces
assembled across papers, it scores 1.0 where RAG lands at 0.0–0.67. It
also wins the failure-mode batch (contradictory and temporal questions)
clearly. RAG's only clean win is one question (q040).

Caveats:

- **Recorded token totals exclude failed runs.** Error rows record no
  tokens, so the 5,720,622 above counts only completed questions. The
  failed q027 retry alone burned 1.37M tokens (LangSmith trace), and the
  two first-pass failures burned more — true agent usage is at least
  7.09M tokens, so the true ratio is at least 30x, not the recorded 24x.

- **The agent's 0.838 still has one infrastructure zero.** q027 hits the
  recursion limit at both 60 and 100 steps — a genuine agent-loop failure,
  diagnosed from its LangSmith trace: 45 `read_paper` calls re-reading two
  papers with near-identical queries, 1.37M tokens, no progress per step.
  The first retry attempt had failed differently — all three hit OpenRouter
  504 timeouts during a window when the model's availability was 0% (per
  OpenRouter's own status page). Fix candidates (no-repeat rule, per-paper
  read cap, tool dedupe) are documented in `prompt-evolution.md` for
  future work, not applied to TEST — the frozen protocol forbids tuning on
  TEST. Hardest question overall is q013: RAG scored 0/2, the agent 1/2.

Cost of the win: the agent is 2x slower and 24x the tokens as recorded
(at least 30x true, see above) for +54 pooled facts.

A fresh re-judge of the 19 imperfect TEST questions agreed with the
recorded verdicts on 14 and disagreed on 4 (2 each way, net +1 fact) —
judge instability does not change the verdict. The genuine misses are
synthesis/completeness drops, not retrieval: the agent cited the right
papers in every case but dropped specific mechanisms (e.g. DAPO's
Clip-Higher and overlong shaping, GPTQ being second-order, ChatDev's role
reversal). Full adjudication: `prompt-evolution.md`.

## How it works

**Corpus.** 100 recent arXiv papers across 7 topics that I am most intrested currently: attention architectures,
post-training, RL, loop transformers, low-bit training, agent harnesses,
and RLM (reasoning language models). Every paper's exact version is pinned
(`dataset/corpus-versions-pinned.json`) — the eval ingests pinned versions,
not "latest", so results reproduce.

**RAG baseline** (`rag.py`). bge-m3 embeddings (1024-dim) → FAISS
IndexFlatIP over 9,419 chunks → top-8 retrieval → Nemotron-3-Ultra answers
with `[arXiv:ID]` citations. No reranker, no tools, no planning.

**Agent** (`agent.py`, `tools.py`). LangChain Deep Agents SDK, same
generator model as the baseline. Two corpus tools, both over the same FAISS
index: `search_corpus` (semantic search over all chunks) and `read_paper`
(fetch and verify passages from one paper before citing it), plus a
`paper_reader` subagent for parallel evidence gathering. No web access. The system prompt's workflow: break
the question into claims, search several ways, verify every fact with
`read_paper`, report each paper's own stated result, report both sides when
papers disagree, and re-read the question for completeness before
finalizing.

**Scoring** (`scoring.py`). Three metrics, same scorer for both systems:

- _Citation precision/recall_ — cited arXiv IDs vs the question's
  supporting papers.
- _Fact coverage_ — an LLM judge checks each required fact against the
  answer (one judge call per question, all facts at once), using the gold
  answer and verbatim evidence passages as reference.
- _Retrieval recall_ (RAG only) — supporting papers present in top-k.
  Paper-level only: it shows the right papers were retrieved, not that
  the needed passages were.

Scoring is on `required_facts`, never on verbatim gold match: an answer
that correctly challenges an unsupported premise must not score lower than
one reproducing a flawed gold.

Judge failures (API error, timeout, malformed verdict) raise an error and
are recorded separately (`judge_error` on the row, coverage null) — never
scored as the agent supporting zero facts. `scoring.py` validates the
judge's response strictly: fact IDs must be exactly 1..n, and each
verdict must be a real JSON boolean (a string `"false"` is truthy in
Python and must never be coerced).

**Observability.** LangSmith tracing throughout (tokens, latency, tool
calls) — the agent's steps, the RAG answers, and the judge calls.

## The eval set (frozen 2026-11-24)

- 65 questions, 15 DEV / 50 TEST, 216 required facts, 216 verbatim
  evidence passages (one per fact).
- Q01–Q50 are multi-hop; Q51–Q65 are failure-mode questions (single-hop,
  contradictory, temporal).
- Frozen file: `dataset/eval-set-frozen.jsonl`,
  sha256 `842a619459e4acef3627d8ffb87fa4391de25553621c864500a7fa363dfc98a4`.
  **Do not edit it** — any change needs a new version + checksum. Full
  manifest: `dataset/eval-freeze-manifest.md`.
- DEV is for building and tuning. TEST runs once, at the end, for the final
  report — never tune on it.

**Prompt evolution.** The agent's prompt was hand-tuned on DEV with a
version tracker (`prompt-evolution.md`): v1 (0.931) → v2, which adds three
steps — own-paper attribution, report both sides on disagreement, and a
completeness check before finalizing. v2 fixed 2 of v1's 6 missed facts and
cost 1 regression; headline flat (0.929).

## Repo layout

```
research_agent/
├── README.md
├── prompt-evolution.md          # prompt version log (v1 → v2, DEV results)
├── .env.example
├── src/research_agent/
│   ├── download_corpus.py   # download the 100 pinned PDFs (stdlib only)
│   ├── ingest.py            # chunk + embed + FAISS index (9,419 chunks)
│   ├── rag.py               # RAG baseline: retrieve top-k, answer, cite
│   ├── scoring.py           # citation P/R, fact-coverage judge, retrieval recall
│   ├── run_eval.py          # run RAG over a split (DEV/TEST) and score it
│   ├── tools.py             # search_corpus + read_paper tools for the agent
│   ├── agent.py             # Deep Agents agent + paper_reader subagent
│   ├── run_agent_eval.py    # run the agent over a split, same scorer as RAG
│   └── inspect_misses.py    # re-judge missed facts, adjudicate judge vs real miss
└── dataset/
    ├── eval-set-frozen.jsonl      # frozen eval (65 q, sha256 above)
    ├── corpus-versions-pinned.json   # exact arXiv version per paper
    ├── dev.jsonl / test.jsonl        # per-split extracts (15 / 50)
    ├── eval-freeze-manifest.md
    ├── corpus/                       # 100 PDFs — gitignored, download to rebuild
    ├── index/                        # FAISS index — gitignored, rebuild via ingest.py
    └── results/                      # eval outputs (results + summaries, committed)
```

## Reproduce

Python 3.13, [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

`.env` (see `.env.example`):

```
OPENROUTER_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=research-agent-rag
```

Generator model: `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter.
Free-tier limits: 20 req/min, 50 req/day by default, 1,000/day after a
one-time $10 credit purchase (cap resets midnight UTC / 4pm PST). Check
remaining budget before a long run:

```bash
KEY=$(grep '^OPENROUTER_API_KEY=' .env | cut -d= -f2-)
curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY"
```

```bash
# 1. Download the pinned corpus (100 PDFs, 3s delay between requests, resume-safe)
python3 src/research_agent/download_corpus.py

# 2. Build the index (the slow part, ~1 hour for 9,419 chunks)
uv run python src/research_agent/ingest.py

# 3. RAG baseline, DEV 15 (~30 LLM calls)
EVAL_SPLIT=dev uv run --env-file .env python src/research_agent/run_eval.py

# 4. Agent, DEV 15 (~150-180 calls, ~25 min)
EVAL_SPLIT=dev uv run --env-file .env python src/research_agent/run_agent_eval.py

# 5. TEST 50 — run once, at the end. Agent ≈ 500 calls / 1.5-2h, RAG = 100 calls / ~1h.
EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_agent_eval.py
EVAL_SPLIT=test uv run --env-file .env python src/research_agent/run_eval.py
```

Long runs: use `nohup ... &` or tmux, and `caffeinate -i` on a Mac so sleep
doesn't pause the run. If a run is interrupted, resume without redoing
finished questions: `RESUME=1 EVAL_SPLIT=test ...`. To re-run specific
questions, delete their rows from the results file first, then resume (and
raise `AGENT_RECURSION_LIMIT` if they hit the 60-step cap).

Miss adjudication (DEV):

```bash
uv run --env-file .env python src/research_agent/inspect_misses.py
```

## future plans

- closed corpus, RAG vs agent — done.
- open web vs ChatGPT/ Claude research.
