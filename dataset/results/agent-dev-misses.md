# Agent DEV misses — per-fact inspection

## q001 — recorded 3/4, fresh re-judge 3/4 (agrees)

Question: FlashAttention, MLA, and TokenGate all claim to fix long-context cost — but which cost does each actually fix: compute, KV-cache memory, or prefill time? Give one mechanism per paper.

- [SUPPORTED] FlashAttention targets attention IO with exact tiled attention, rather than changing the attention approximation.
- [SUPPORTED] MLA compresses keys and values jointly to reduce the KV cache.
- [MISSED] MLA also caches a separate positional key.
- [SUPPORTED] TokenGate learns token pruning to reduce prefill time and memory.

Agent answer:

```
**FlashAttention** (arXiv:2307.08691) — fixes **compute / memory-I/O cost** of the attention operation itself.  
Mechanism: **tiling the Q/K/V matrices into blocks that fit in on-chip SRAM and using the online-softmax trick to avoid ever materializing the N×N attention matrix (S, P) in HBM**, turning quadratic HBM reads/writes into linear ones [arXiv:2307.08691 p.1, p.4–p.5].

**MLA (Multi-head Latent Attention)** (arXiv:2405.04434) — fixes **KV-cache memory** during inference.  
Mechanism: **low-rank joint compression of keys and values into a single latent vector c_KV_t of dimension d_c ≪ n_h·d_h**, so only this compressed vector is cached per layer (d_c·L elements total) instead of full K and V [arXiv:2405.04434 p.4, p.7].

**TokenGate** (arXiv:2610.26754) — fixes **prefill time (TTFT) and peak prefill memory**.  
Mechanism: **a learned gate module inserted at layer L that scores all tokens and keeps only the top-K**, so every subsequent layer processes only K ≪ N tokens, reducing both compute and activation memory for the prefill phase [arXiv:2610.26754 p.1–p.2].
```

## q003 — recorded 4/6, fresh re-judge 4/6 (agrees)

Question: GQA, MQA, and MLA: what is stored per token in each, and why did the field move from sharing heads (MQA/GQA) to compressing them (MLA)?

- [SUPPORTED] MQA shares a single key/value head across query heads.
- [MISSED] MQA reports minor quality degradation compared with baseline.
- [SUPPORTED] GQA uses an intermediate number of key/value heads, one per query-head group.
- [MISSED] GQA reports quality close to MHA with speed comparable to MQA.
- [SUPPORTED] MLA uses low-rank joint KV compression rather than only head sharing.
- [SUPPORTED] The decoupled positional key is also cached in MLA.

Agent answer:

```
Based on the DeepSeek-V2 paper (2405.04434) and the GQA paper (2305.13245), here is what each mechanism stores per token and why the field moved from head-sharing to compression.

---

### What is stored per token (KV cache elements per layer)

| Mechanism | KV cache per token (per layer) | What is cached |
|-----------|-------------------------------|----------------|
| **MHA** | `2 · n_h · d_h` | All keys and values for all `n_h` heads (each of dimension `d_h`) |
| **MQA** | `2 · d_h` | A **single** key head and **single** value head shared across all query heads |
| **GQA** | `2 · n_g · d_h` | `n_g` key heads and `n_g` value heads, each shared by a group of query heads (`n_g` groups, `1 < n_g < n_h`) |
| **MLA** | `(d_c + d_R_h)` | A **compressed latent vector** `c_KV ∈ ℝ^{d_c}` (jointly compressed keys & values) **plus** a **decoupled RoPE key** `k_R ∈ ℝ^{d_R_h}` (shared across heads) |

*Source: Table 1 and §2.1.2–2.1.4 of [arXiv:2405.04434]. For DeepSeek-V2, `d_c = 4 d_h` and `d_R_h = d_h/2`, so MLA’s cache ≈ `4.5 d_h` — equivalent to GQA with only 2.25 groups.*

---

### Why the field moved from sharing heads (MQA/GQA) to compressing them (MLA)

**1. Head-sharing loses representational capacity**  
- MQA forces *all* query heads to attend to the *same* keys and values. GQA relaxes this by using a few groups, but each group still shares one key/value pair.  
- The GQA paper acknowledges this trade-off: “an intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA” [arXiv:2305.13245, p.2].  
- DeepSeek-V2’s ablation confirms the quality gap: “MHA demonstrates significant advantages over GQA and MQA on these benchmarks” [arXiv:2405.04434, p.31, Table 8].

**2. Compression preserves more information while still shrinking the cache**  
- MLA applies a **low-rank joint compression**:  
  `c_KV_t = W_D_KV h_t`  (down-project to latent dimension `d_c ≪ n_h d_h`)  
  Keys and values are reconstructed on the fly via up-projections `W_U_K`, `W_U_V` [arXiv:2405.04434, Eqs. 9–11].  
- During inference, the up-projections are absorbed into the query and output matrices, so **no recomputation overhead** is incurred [arXiv:2405.04434, p.7–8].  
- A **decoupled RoPE key** (`d_R_h` dimensions) is added to carry positional information without breaking the compression [arXiv:2405.04434, Eqs. 14–17].

**3. Result: stronger quality *and* smaller cache**  
- “MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference” [arXiv:2405.04434, p.4].  
- On MoE models, MLA cuts KV cache to **14% (small) / 4% (large)** of MHA’s size while **outperforming MHA** on hard benchmarks [arXiv:2405.04434, p.31–32, Table 9].  
- MLA’s cache equals GQA with only 2.25 groups, yet its capability is rated “Stronger” vs. MHA’s “Strong” and GQA’s “Moderate” [arXiv:2405.04434, Table 1].

---

### Summary
- **MQA/GQA** reduce cache by *sharing* key/value heads → quality drops as sharing intensifies.  
- **MLA** reduces cache by *compressing* keys and values jointly into a low-rank latent vector → retains (even exceeds) MHA quality while achieving far smaller cache than any practical GQA configuration.
```

## q009 — recorded 2/3, fresh re-judge 2/3 (agrees)

Question: Deletion Tuning zeroes <0.05% of weights and matches full fine-tuning, while LoRA adds low-rank updates. What is the practical difference in what you ship per task, and which one forgets less?

- [SUPPORTED] Deletion Tuning learns a binary mask over gate projections rather than additive updates.
- [MISSED] LoRA freezes base weights and introduces learned low-rank matrices.
- [SUPPORTED] In the reported GRPO retention runs, Deletion Tuning retains prior-task accuracy better than the LoRA/FFT baselines.

Agent answer:

```
Based on the Deletion Tuning paper (arXiv:2611.10866) and the LoRA paper (arXiv:2106.09685), here are the verified differences:

## What you ship per task

| Method | What you ship | Size (from Table 1, GRPO runs) |
|--------|---------------|--------------------------------|
| **Deletion Tuning** | A **compressed binary mask** over the gate-projection weights (1 bit per target weight before compression; ~0.03 bits/weight after zstd) | **0.5 MB** (Qwen0.5B) → **8.4 MB** (Llama8B) |
| **LoRA** | The **low-rank factor matrices A and B** (no bias terms), stored in fp32 | **LoRA r=1**: 2.1 MB (Qwen0.5B) → 10.0 MB (Llama8B)<br>**LoRA r=4**: 8.4 MB (Qwen0.5B) → 40.0 MB (Llama8B) |
| **Full fine-tuning (FFT)** | Entire model checkpoint in fp32 | 1,885 MB (Qwen0.5B) → 30,633 MB (Llama8B) |

The Deletion Tuning paper states: "the trained mask is hundreds to thousands of times smaller than the corresponding FFT checkpoint and **smaller than even LoRA r=1** in our main GRPO comparison" [arXiv:2611.10866 p.2, p.8]. The adapter size formulas are given in Appendix A: Deletion Tuning stores `zstd(packbits(1[G > 0]))` while LoRA stores `∑(r·d_in + d_out·r)·4 bytes` [arXiv:2611.10866 p.17].

## Which forgets less

**Deletion Tuning forgets substantially less than LoRA (and FFT).**

The paper measures forgetting via **forward KL** (a predictor of forgetting from Shenfeld et al., 2026b) and **prior-task accuracy** on a six-benchmark suite (HellaSwag, MMLU, TruthfulQA, WinoGrande, IFEval, HumanEval) across three Llama scales [arXiv:2611.10866 p.9]:

| Method | Forward KL (at step 348) | Prior-task accuracy change |
|--------|--------------------------|----------------------------|
| **Deletion Tuning** | **≤ 0.05** at all scales | **Within 1 point of base** throughout training |
| **LoRA r=1** | 0.4 – 1.3 | Falls **up to 5.4 points** below base |
| **LoRA r=4** | 0.4 – 1.3 | Falls **up to 5.4 points** below base |
| **FFT** | 1.0 (Llama1B) – 1.5 (Llama8B) | Ends 1.3 – 3.1 points below base |

The paper concludes: "Deletion Tuning forgets less, with its forward KL remaining low and its prior-task accuracy staying near the base level across all three Llama scales. Under FFT, LoRA, and random sparse fine-tuning, forward KL grows and prior-task accuracy falls" [arXiv:2611.10866 p.2, p.9].

**Practical takeaway**: Deletion Tuning ships a tiny binary mask (sub-MB to single-digit MB) and retains prior capabilities almost perfectly; LoRA ships low-rank matrices (several to tens of MB) and exhibits measurable forgetting (up to 5.4 accuracy points on prior tasks in this study).
```

## q061 — recorded 6/7, fresh re-judge 6/7 (agrees)

Question: Trace KV-cache compression: MQA (2019) → GQA (2023) → MLA (2024). What problem did each step solve, and what did it give up?

- [SUPPORTED] MQA (2019) shares keys and values across heads.
- [MISSED] MQA reported minor quality degradation.
- [SUPPORTED] GQA (2023) uses an intermediate number of KV heads.
- [SUPPORTED] GQA reports quality close to MHA and speed comparable to MQA.
- [SUPPORTED] MLA (2024) uses low-rank joint KV compression.
- [SUPPORTED] MLA also caches a decoupled positional key.
- [SUPPORTED] The reported MLA cache is equivalent to GQA with 2.25 groups.

Agent answer:

```
Based on the three papers in the corpus, here is the trace of KV-cache compression from MQA → GQA → MLA:

---

### **1. Multi-Query Attention (MQA) — Shazeer (2019)**
**Paper:** Ainslie et al. (2023) [arXiv:2305.13245] describes MQA as the baseline.

| Aspect | Detail |
|--------|--------|
| **Problem solved** | Drastically reduces KV-cache size and memory-bandwidth pressure during autoregressive decoding. By sharing **a single key head and a single value head across all query heads**, the KV cache shrinks by a factor of *H* (the number of heads) compared to MHA. |
| **What it gave up** | **Quality degradation.** The paper states: “MQA can lead to quality degradation” [arXiv:2305.13245 p.1]. In DeepSeek-V2’s 7B dense ablation, MQA scores **33.2 / 37.9 / 30.0 / 34.6** on BBH / MMLU / C-Eval / CMMLU, while MHA scores **37.0 / 45.2 / 42.9 / 43.5** [arXiv:2405.04434 p.32]. |

---

### **2. Grouped-Query Attention (GQA) — Ainslie et al. (2023)**
**Paper:** [arXiv:2305.13245]

| Aspect | Detail |
|--------|--------|
| **Problem solved** | Interpolates between MHA and MQA: divides query heads into *G* groups, each sharing **one key head and one value head**. This retains most of MQA’s speed (KV cache ∝ *G* instead of *H*) while recovering quality. The paper shows “uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA” [arXiv:2305.13245 p.1]. |
| **What it gave up** | • **Residual quality gap vs. MHA** — DeepSeek-V2’s 7B ablation shows GQA-8 at **35.6 / 41.2 / 37.7 / 38.4**, still below MHA [arXiv:2405.04434 p.32].<br>• **Less aggressive cache reduction** — KV cache scales with number of groups *G* (2 *n_g d_h l* elements) rather than a single head [arXiv:2405.04434 p.9]. |

---

### **3. Multi-head Latent Attention (MLA) — DeepSeek-V2/V3 (2024)**
**Papers:** [arXiv:2405.04434] (DeepSeek-V2), [arXiv:2412.19437] (DeepSeek-V3)

| Aspect | Detail |
|--------|--------|
| **Problem solved** | **Low-rank joint compression** of keys and values into a shared latent vector *c_KV* (dimension *d_c* ≪ *n_h d_h*). During inference only *c_KV* and a small decoupled RoPE key *k_R* (dimension *d_R_h*) are cached: **(*d_c* + *d_R_h*) * l* elements per token**. For DeepSeek-V2 this equals “GQA with only 2.25 groups” but **outperforms MHA** on benchmarks [arXiv:2405.04434 p.8–9, p.32]. |
| **What it gave up** | • **Architectural complexity** — requires down-projection (*W_D_KV*), up-projections (*W_U_K*, *W_U_V*), and a separate RoPE key pathway (*W_K_R*) [arXiv:2412.19437 p.7–8].<br>• **Extra cached vector for RoPE** — the decoupled key *k_R* adds *d_R_h l* elements (DeepSeek-V2 sets *d_R_h* = *d_h*/2) [arXiv:2405.04434 p.9].<br>• The papers claim “best of both worlds” (stronger performance + smaller cache) and do not report a quality regression; the trade-off is primarily **implementation complexity and the RoPE cache overhead**. |

---

### **Summary Table**

| Method | KV Cache per Token (elements) | Quality vs. MHA | Key Mechanism |
|--------|-------------------------------|-----------------|---------------|
| **MHA** | 2 *n_h d_h l* | Baseline (strong) | Independent K,V per head |
| **MQA** (2019) | 2 *d_h l* | **Weak** (large drop) | Single shared K,V head |
| **GQA** (2023) | 2 *n_g d_h l* | **Moderate** (close) | *G* groups, each with shared K,V |
| **MLA** (2024) | (*d_c* + *d_R_h*) *l* ≈ 9.2 *d_h l* | **Stronger** (beats MHA) | Low-rank joint KV compression + decoupled RoPE key |

**Sources:** [arXiv:2305.13245], [arXiv:2405.04434], [arXiv:2412.19437]
```
