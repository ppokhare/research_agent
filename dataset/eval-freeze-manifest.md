# Eval set v2 — freeze manifest

**Status:** Do not edit `eval-set-frozen.jsonl` — any change needs a new version + new checksum.

## Frozen file

- `eval-set-frozen.jsonl` — 109,933 bytes, 65 records
- sha256: `842a619459e4acef3627d8ffb87fa4391de25553621c864500a7fa363dfc98a4`

## Contents (validated at merge)

- 65 questions: q001–q065, no duplicates, no gaps
- Split: 15 DEV / 50 TEST — DEV is for building/tuning only; TEST is run once for the final report
- Required facts: 216; evidence passages: 216 (1 per fact, aligned by array index)
- Corpus: 100 verified arXiv papers, all supporting/evidence paper IDs are members
- Question wording in the frozen file matches the v2 draft exactly (0 mismatches after the 8 accepted rewrites)
- When ingesting the corpus, download the pinned versions (e.g. `2501.12948v2`), not "latest".

## Source files (merged, unchanged)

- `eval-dev-verified.jsonl` — sha256 `18426c6e4fb66d9a007ddab89bde6d742df4aa93723ec39367b6e63217c36972`
- `eval-test-batch1-verified.jsonl` — sha256 `0098c400bd2fa9e53eca1b2a17b0c3b218651b1645baffd257a44d3e30e87169`
- `eval-test-batch2-verified.jsonl` — sha256 `19a51770a9beb044ca655104d033f1b2d413d9e61c587c6e8ca36abd65189aec`

## Retrieval exceptions (recorded in evidence section fields)

- AgentBench (Q37): ICLR 2024 conference PDF (arXiv PDF size limit); quote also matches arXiv abstract
- AWQ (Q28, Q64): arXiv v1 PDF (latest PDF size limit)
- MetaGPT (Q39): arXiv v1 PDF (latest PDF size limit)
- OSWorld (Q40): NeurIPS 2024 PDF, cross-checked arXiv HTML
- StreamingLLM (Q46): ICLR 2024 PDF, cross-checked arXiv HTML
- LongBench (Q47): ACL 2024 PDF, cross-checked arXiv HTML

## Scoring rule (from DEV verification)

Score on required_facts, not verbatim gold match. An agent that correctly challenges an unsupported premise must not score lower than a system that reproduces a flawed gold answer. Q48/Q50/Q60 are open-ended by design — grade evidence-backed reasoning.
