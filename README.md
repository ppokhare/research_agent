# Deep Research Agent vs RAG — ML Literature Review

Does an agentic literature-review system actually beat plain RAG on hard,
multi-hop questions? This repo builds both on the **same closed corpus of
100 arXiv papers**, with the **same generator model** and the **same
judge**, so the comparison isolates agentic behaviour: planning, multiple
searches, per-paper verification, and sub-agent evidence gathering.

By [Prabesh Pokharel](https://github.com/ppokhare).

## Results

Final head-to-head on the frozen TEST 50 (run once, 2026-11-25):

|                         | Agent (Deep Agents) | RAG baseline   | Difference |
| ----------------------- | ------------------- | -------------- | ---------- |
| Fact coverage           | **0.838** (130/157) | 0.526 (76/157) | **+0.312** |
| Citation precision      | 0.835               | 0.769          | +0.066     |
| Citation recall         | **0.903**           | 0.652          | **+0.251** |
| Perfect questions       | 31 / 50             | 11 / 50        | +20        |
| Zero-coverage questions | 1                   | 7              |            |
| Mean latency            | 88 s                | 43 s           | 2x slower  |
| Total tokens            | 5,720,622           | 234,414        | ~24x       |

The coverage gap widened to +0.312 after a retry cleared two of the
three infrastructure failures (DEV gap was +0.282), so the edge is stable
across two different question sets, not a DEV artifact. The agent's wins
are multi-hop synthesis: on questions that need pieces assembled across
papers, it scores 1.0 where RAG lands at 0.0–0.67. It also wins the
failure-mode batch (contradictory and temporal questions) clearly. RAG's
only clean win is one question (q040).

Two honest caveats:

- **Retrieval is not the bottleneck on hard questions.** RAG's retrieval
  recall was actually _better_ on TEST (0.702) than on DEV (0.567), yet its
  coverage fell. The generator had the evidence and still couldn't assemble
  the answers. Synthesis, not search, is what the agent adds.
- **The agent's 0.838 still has one infrastructure zero.** q027 hits the
  recursion limit at both 60 and 100 steps (0 tool calls recorded) — a
  genuine agent-loop failure, not a timeout, and the one question left to
  diagnose (check its LangSmith trace before raising the limit again). The
  other two retry targets cleared: q047 went 3/3 and q013 1/2. The first
  retry attempt had failed differently — all three hit OpenRouter 504
  timeouts during a window when the model's availability was 0% (per
  OpenRouter's own status page). Hardest question overall is q013: RAG
  scored 0/2, the agent 1/2.

Cost of the win: the agent is 2x slower and ~24x the tokens for +54 facts.
On the free tier that is $0; on paid API it is the trade-off to price.

A fresh re-judge of the 19 imperfect TEST questions agreed with the
recorded verdicts on 14 and disagreed on 4 (2 each way, net +1 fact) —
judge instability does not change the verdict. The genuine misses are
synthesis/completeness drops, not retrieval: the agent cited the right
papers in every case but dropped specific mechanisms (e.g. DAPO's
Clip-Higher and overlong shaping, GPTQ being second-order, ChatDev's role
reversal). Full adjudication: `prompt-evolution.md`.

## How it works

**Corpus.** 100 arXiv papers across 7 topics: attention architectures,
post-training, RL, loop transformers, low-bit training, agent harnesses,
and RLM (reasoning language models). Every paper's exact version is pinned
(`dataset/corpus-versions-pinned.json`) — the eval ingests pinned versions,
not "latest", so results reproduce.

**RAG baseline** (`rag.py`). bge-m3 embeddings (1024-dim) → FAISS
IndexFlatIP over 9,419 chunks → top-8 retrieval → Nemotron-3-Ultra answers
with `[arXiv:ID]` citations. No reranker, no tools, no planning. The
embedder choice is deliberate: NV-Embed-v2 is stronger but ~15 GB and does
not fit a 16 GB machine; bge-m3 is a credible retriever, chosen so the
baseline is a fair opponent, not a strawman. (`EMBED_MODEL` switches to
NV-Embed-v2 on a bigger machine.)

**Agent** (`agent.py`, `tools.py`). LangChain Deep Agents SDK, same
generator model as the baseline. Two corpus tools, both over the same FAISS
index: `search_corpus` (semantic search over all chunks) and `read_paper`
(fetch and verify passages from one paper before citing it), plus a
`paper_reader` subagent for parallel evidence gathering. No web access —
Track A is closed-corpus by design. The system prompt's workflow: break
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

Scoring is on `required_facts`, never on verbatim gold match: an answer
that correctly challenges an unsupported premise must not score lower than
one reproducing a flawed gold.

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
- 8 question rewrites were accepted during verification (false-premise /
  out-of-corpus fixes). 6 papers are verified against conference PDFs
  rather than arXiv (arXiv PDF size limits) — see the freeze manifest.

**Prompt evolution.** The agent's prompt was hand-tuned on DEV with a
version tracker (`prompt-evolution.md`): v1 (0.931) → v2, which adds three
steps — own-paper attribution, report both sides on disagreement, and a
completeness check before finalizing. v2 fixed 2 of v1's 6 missed facts and
cost 1 regression; headline flat (0.929). DSPy was considered and rejected
for now: the optimizer would need dozens of full evals on a 15-question DEV
set (overfit risk) and a rewrite of the Deep Agents loop. Few-shot demos
from v1's own perfect traces and a DSPy pilot on the RAG prompt remain open
options.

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

## Status

- **Track A (closed corpus, RAG vs agent) — done.** Results above.
- Track B (open web vs ChatGPT / Claude research apps, manual, small
  subset) — deferred.
- Hugging Face dataset upload — deferred until the project is done.
- The companion project, Qwen post-training (SFT vs RL / on-policy
  distillation via Tinker), lives separately and is not in this repo.
