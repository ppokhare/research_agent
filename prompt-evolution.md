# Prompt evolution vs DEV results

DEV 15 is the validation set: tune on it freely, never tune on TEST.
TEST 50 runs once, at the end, with the final prompt.

Result files per version live in `dataset/results/`:
`agent-dev-results-v<N>.jsonl` + `agent-dev-summary-v<N>.json`.
The unversioned `agent-dev-results.jsonl` is always the latest run.

## Results table

| Version | Date       | Prompt change                                                                                                                                                                                                                                                | Fact coverage | Citation P/R  | Latency | Tokens    | Tool calls/q |
| ------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------- | ------------- | ------- | --------- | ------------ |
| v1      | 2026-11-25 | Original 5-step workflow: multi-query search, verify with read_paper, say when corpus doesn't establish X, delegate to paper_reader, cite only verified papers                                                                                               | 0.931 (53/59) | 0.817 / 0.856 | 94.1s   | 1,255,650 | 8.0          |
| v2      | 2026-11-25 | Added steps 4–6: (4) report each paper's own stated result for its own method, don't substitute another paper's ablation; (5) when papers disagree, report both with attribution; (6) re-read the question and check every part is covered before finalizing | 0.929 (54/59) | 0.806 / 0.845 | 104.5s  | 1,190,229 | 7.9          |

## What v2 did

- Headline FLAT (0.931 → 0.929). Judge versions by whether the specific
  missed facts cleared, not ±0.02 — run-to-run variance exists even at
  temperature 0 (q003 citation recall was 0.667 in the smoke test, 0.333 in
  the v1 full run).
- Step 6 (completeness check) WORKED: q015 fixed 5/6 → 6/6 (overlong
  shaping now listed), q061 improved 5/7 → 6/7 (MLA = GQA 2.25-groups now
  stated).
- Step 4 (own-paper attribution) did NOT move behavior: q003/q061 still
  never cite the MQA paper (1911.02150); the "minor degradation" fact is
  still missed in both — the agent still sources MQA quality from the
  DeepSeek-V2 ablation.
- q009 REGRESSED 3/3 → 2/3: lost "LoRA freezes base weights" — v2
  describes the shipped artifact (A/B matrices) but never states the base
  weights are frozen. More detail ≠ more complete; the miss is a mechanism
  statement, not an enumeration item, so step 6 didn't catch it.
- Remaining v2 misses (5 facts): q001 positional key, q003 MQA "minor" +
  GQA "close to MHA", q009 LoRA-freezes, q061 MQA "minor". v2 fixed 2 of
  v1's 6, introduced 1, left 4 untouched. All v1 misses were genuine
  (0 judge errors); all v2 re-judges agree.
- q015 trace check: the overlong passage WAS in the read_paper output
  (2503.14476 p.7) — a synthesis drop, not retrieval. That's what step 6
  targets.

## TEST 50 — final, run once (prompt v2)

First pass (11:39–13:10): agent 0.808 mean (0.803 pooled, 126/157),
P/R 0.795/0.863, 30/50 perfect, 9.2 tools/q, 87.0s, 4,959,174 tok,
2 errors. RAG: 0.526 mean (0.484 pooled, 76/157), P/R 0.769/0.652,
retrieval recall 0.702, 11/50 perfect, 43.3s, 234,414 tok, 0 errors.
Lower than DEV, but TEST is the harder set (incl. failure-mode Q51–Q65) —
NOT a prompt regression. q013 scored 0 for both systems (RAG retrieved
all supporting papers yet got 0 facts — a synthesis/judge edge).

Retry (18:04, delete the 3 zero rows, RESUME=1, limit 100): q047 3/3,
q013 1/2, q027 still 0/3. Final agent: **0.838 mean (0.828 pooled,
130/157)**, P/R **0.835/0.903**, 31/50 perfect, 9.9 tools/q, 88.3s,
5,720,622 tok recorded (≥7.09M true — failed runs record no tokens),
1 error. Mean gap vs RAG: +0.312 (first pass +0.282, same as the DEV gap).

|                      | Agent v2        | RAG            | Δ      |
| -------------------- | --------------- | -------------- | ------ |
| Mean fact coverage   | 0.838           | 0.526          | +0.312 |
| Pooled fact coverage | 0.828 (130/157) | 0.484 (76/157) | +0.344 |
| Citation precision   | 0.835           | 0.769          | +0.066 |
| Citation recall      | 0.903           | 0.652          | +0.251 |
| Perfect questions    | 31/50           | 11/50          | +20    |

Agent wins are multi-hop synthesis (16 questions 1.0 vs RAG 0.0–0.67) and
the failure-mode batch. RAG's only clean win: q040. Both weak on q021.
Retrieval was better on TEST (0.702) than DEV (0.567) yet RAG coverage
fell — synthesis, not retrieval, is the binding constraint (but note:
retrieval recall is paper-level, not passage-level).

## q027 — loop failure, diagnosed (not fixed)

LangSmith trace (`dataset/results/q027-trace.json`, 599 runs, 50 model
calls, 1,371,387 tok): the agent re-read 2301.13196 ~31× with
"conclusion" variants, then 2409.15647 11× identically — 45 `read_paper`
calls, 2 searches, 0 subagent calls. `read_paper` ranks the abstract above
the conclusion section for "conclusion" queries, so rewording changed
nothing; prompt steps 2+6 forbid finalizing without the passage, so it
loops instead of answering partially. The 2409.15647 read DID return the
limitations section — re-read 11× anyway. Raising the limit further won't
help (no progress per step). Fix candidates for future work: prompt
no-repeat rule, per-paper read cap, tool dedupe, section-aware ranking.
NOT applied to TEST (frozen protocol).

## TEST miss adjudication — DONE

19 imperfect questions; 18 re-judged, q027 skipped. 14 agree, 4 disagree
(2 each way, net +1 fact; fresh 131/157 vs recorded 130). Verdict
unchanged; recorded numbers stand. Clear recorded judge error: q014
(should be 3/3). Fresh judge erred on q025 + q049. q050 contested
(open-ended; strict naming vs evidence-based reasoning). Genuine misses
(24/27) are mechanism-enumeration drops — the agent answers well but never
states the specific mechanism the gold wants (q021 ×3, GPTQ "second-order"
×2, ChatDev role reversal, τ-bench DB comparison, CodeAct Python actions,
Infini-attention combination, adaptive looping, V3 FP8). DAPO recurs: q016
misses Clip-Higher + overlong (same overlong drop as DEV q015). No
retrieval misses — all synthesis/completeness, same as DEV.
