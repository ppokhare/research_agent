# Agent TEST misses — per-fact inspection

## q014 — recorded 2/3, fresh re-judge 3/3 (DISAGREES with recorded)

Question: Self-Instruct generates its own instruction data; Qwen2.5 and Llama 3 post-train at massive scale. What is the failure mode that self-generated data and scaled post-training share, and how does each paper mitigate it?

- [SUPPORTED] Self-Instruct filters invalid or redundant generated examples.
- [SUPPORTED] Qwen2.5 filters incorrect answers and flawed reasoning.
- [SUPPORTED] Llama 3 uses reward-model selection during rejection sampling.

Agent answer:

```
Based on my review of the three papers, the shared failure mode is **quality and diversity limitations in self-generated/synthetic data that cause performance to plateau** — the model's own generations are constrained by its current capabilities and biases, so simply generating more data stops helping.

---

### Self-Instruct (Wang et al., 2022) — [arXiv:2212.10560]

**Failure mode:**  
When finetuning on increasing amounts of self-generated instruction data, performance “almost plateaus after 16K” instructions on user-oriented tasks, and plateaus even earlier (hundreds of instructions) on SUPER-NI. The paper attributes this to the generated data being “distinct from typical NLP tasks in SUPER-NI” and flags “Data quality” as a limiting factor [p.8].

**Mitigation:**  
The pipeline applies **automatic heuristic filtering** at each iteration: after generating instructions and instances, “various heuristics are used to automatically filter low-quality or repeated instructions, before adding the remaining valid tasks to the task pool” [p.2]. This includes deduplication and validity checks (e.g., classifying whether an instruction is a classification task, checking output format) [p.3, p.15].

---

### Qwen2.5 / Qwen2.5-Math (Qwen Team, 2024) — [arXiv:2412.15115], [arXiv:2409.12122]

**Failure mode:**  
The reports explicitly note “quality issues in our rejection-sampled data, such as code blocks containing bugs” and that synthetic data can suffer from “difficulty in following instructions, code syntax errors, incorrect code generation, and difficulty in fixing bugs” [2407.21783 p.21; 2412.15115 p.19].

**Mitigation:**  
1. **Reward-model-guided filtering:** A proprietary general reward model and a specialized math reward model (Qwen2.5-Math-RM-72B) score and filter synthetic data; “the quality of this synthesized data is further enhanced through rigorous filtering using our proprietary general reward model and the specialized Qwen2-Math-RM-72B model” [2412.15115 p.3].  
2. **Rejection sampling with reward models:** For math, “we train a reward model on massive sampling from previous models and apply it to the iterative evolution of data in supervised fine-tuning” [2409.12122 p.3]; majority voting selects the most probable correct reasoning paths [p.7].  
3. **Back-translation and length constraints:** For long-output generation, “we employ back-translation techniques to generate queries for long-text data from pre-training corpora, impose output length constraints, and use Qwen2 to filter out low-quality paired data” [2412.15115 p.5].  
4. **Iterative data evolution:** Better models → better reward models → better synthetic data → better models, in a loop [2409.12122 p.3].

---

### Llama 3 (Meta, 2024) — [arXiv:2407.21783]

**Failure mode:**  
Same synthetic-data quality problems: “code blocks containing bugs,” “difficulty in following instructions, code syntax errors, incorrect code generation, and difficulty in fixing bugs” [p.19, p.21].

**Mitigation:**  
1. **Rejection sampling at scale:** For each prompt, sample K=10–30 outputs from the latest policy and “use our reward model to select the best candidate” [p.18].  
2. **System-prompt steering:** “During the rejection sampling process, we used code specific system prompts to improve code readability, documentation, thoroughness, and specificity” [p.21].  
3. **Execution and model-as-judge verification:** “Filter: Using the original code as a reference, we prompt the Llama 3 to determine the quality of the output… we then use the generated examples that have the highest self-verification scores in SFT” [p.21].  
4. **Diverse synthetic generation:** “In-context learning with carefully crafted system prompts, guided mutation of seed prompts based on new attack vectors, and advanced algorithms including Rainbow Teaming… which generate prompts constrained across multiple dimensions of diversity” [p.43].  
5. **Multiple post-training rounds:** Repeated SFT + DPO cycles on a mix of human-annotated and synthetic data [p.15–16].

---

### Summary

| Paper | Shared Failure Mode | Key Mitigations |
|-------|---------------------|-----------------|
| **Self-Instruct** | Plateau from low-diversity, low-quality self-generated data | Heuristic filtering of low-quality/repeated instructions |
| **Qwen2.5 / Qwen2.5-Math** | Synthetic data contains bugs, reasoning errors, instruction-following failures | Reward-model scoring + rejection sampling; iterative data–model co-evolution; back-translation + length constraints |
| **Llama 3** | Same synthetic quality issues (bugs, syntax errors, poor instruction following) | Large-scale rejection sampling (K=10–30) with reward models; system-prompt steering; execution + model-as-judge verification; diversity-promoting synthetic generation (Rainbow Teaming); multi-round SFT/DPO |

All three recognize that **naïve self-generation hits a quality/diversity ceiling**, and all move beyond simple filtering to **learned reward signals, verification mechanisms, and iterative improvement loops** to keep synthetic data useful at scale.
```

## q016 — recorded 4/6, fresh re-judge 4/6 (agrees)

Question: DeepSeek-R1 proves pure RL can elicit reasoning without CoT bootstrapping. Dr. GRPO and DAPO both modify GRPO afterwards. What did R1 leave broken that the follow-ups had to fix?

- [SUPPORTED] The R1 paper reports pure-RL reasoning gains for R1-Zero.
- [SUPPORTED] Dr. GRPO identifies bias from length and reward-standard-deviation weighting.
- [MISSED] DAPO introduces Clip-Higher to avoid entropy collapse.
- [SUPPORTED] DAPO introduces dynamic sampling to improve training efficiency.
- [SUPPORTED] DAPO introduces token-level policy gradient loss.
- [MISSED] DAPO introduces overlong reward shaping.

Agent answer:

```
Based on my research across the three papers, here's what DeepSeek-R1 (specifically R1-Zero, the pure RL variant) left unresolved that Dr. GRPO and DAPO subsequently addressed:

## Issues R1-Zero Itself Acknowledged
The R1 paper explicitly states that **DeepSeek-R1-Zero** (the pure RL model) "faces challenges such as poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought response" and has "limited performance in broader areas such as writing and open-domain question answering" [arXiv:2501.12948 p.2, p.6]. R1 then fixes these via a multi-stage pipeline adding cold-start SFT and language-consistency rewards.

## Issues in the Underlying GRPO Algorithm (Used by R1-Zero) That Follow-Ups Fixed

### 1. **GRPO Optimization Bias** — Dr. GRPO [arXiv:2503.20783]
Dr. GRPO identifies two biases in the GRPO objective that R1-Zero inherited:
- **Length bias**: GRPO divides the per-token loss by response length `|oi|`. For incorrect responses (negative advantages), this *reduces* the penalty on longer outputs, causing the policy to prefer lengthier incorrect responses. Dr. GRPO shows this "artificially increases response length (especially for incorrect outputs) during training" [arXiv:2503.20783 p.1, p.6].
- **Question-level difficulty bias**: GRPO normalizes advantages by `std({R(q, o1), ..., R(q, oG)})` *per question*. Questions with low reward variance (very easy or very hard) get upweighted, creating an optimization bias across questions [arXiv:2503.20783 p.6].

Dr. GRPO removes both normalization terms, recovering an unbiased PPO-style objective and achieving better token efficiency.

### 2. **Entropy Collapse** — DAPO [arXiv:2512.07611]
DAPO identifies that GRPO (and thus R1-Zero) suffers from **entropy collapse**: when all sampled outputs for a query receive identical high rewards (all correct), the group-relative advantages collapse to zero, leaving *no gradient signal* for policy updates [arXiv:2512.07611 p.7]. 

DAPO fixes this with **dynamic sampling**: it keeps resampling until each prompt's group contains both correct and incorrect outputs, guaranteeing non-zero advantages. DAPO also addresses **reward noise** and **training instability** with token-level loss normalization and an asymmetric clipping range [arXiv:2512.07611 p.6, p.8].

---

**Summary**: R1-Zero proved pure RL works but left two layers of problems:
1. **Model-level**: readability, language mixing, narrow capabilities (fixed by R1's multi-stage pipeline)
2. **Algorithm-level (GRPO)**: length/difficulty bias (fixed by Dr. GRPO) and entropy collapse (fixed by DAPO's dynamic sampling)
```

## q021 — recorded 2/5, fresh re-judge 2/5 (agrees)

Question: GPPO claims to unify PPO, GRPO, and DAPO. What is the unifying axis, and does that make the three algorithms interchangeable in practice?

- [SUPPORTED] GPPO’s design axes are divergence and its estimator.
- [SUPPORTED] GPPO interprets DAPO’s asymmetric clipping as KL divergence under single-sample Monte Carlo estimation.
- [MISSED] PPO includes a clipped surrogate objective.
- [MISSED] GRPO replaces the critic with group-score baseline estimation.
- [MISSED] DAPO adds training mechanisms beyond proximal clipping.

Agent answer:

```
Based on the GPPO paper (arXiv:2610.13015), here is the answer:

## The Unifying Axis

GPPO unifies PPO, GRPO, DAPO (and other variants like DPPO, RIPO) through a **principled two-dimensional design space: Divergence × Estimator**.

- **Divergence axis (f-divergence choice)**: The paper establishes a generalized *f-divergence trust-region theory* showing that different f-divergences induce distinct geometries and policy-update dynamics. The paper evaluates four divergences: Total Variation (TV), Pearson χ², Hellinger, and KL.
- **Estimator axis (estimator topology)**: GPPO generalizes how divergences are estimated, introducing novel estimator topologies (Monte Carlo, Atomic, Binary) that provide more faithful divergence estimates than the conventional single-sample MC estimation.

Under this framework, each algorithm maps to a specific cell in the Divergence × Estimator grid:
- **PPO / GRPO** → TV divergence + MC estimator (f<sub>TV</sub>, T<sub>MC</sub>)
- **DAPO** → KL divergence + MC estimator (f<sub>KL</sub>, T<sub>MC</sub>)
- **DPPO** → TV divergence + Binary estimator (f<sub>TV</sub>, T<sub>Bin</sub>)
- **RIPO** → Pearson χ² divergence + Atomic estimator (f<sub>χ²</sub>, T<sub>Atom</sub>)

The paper states: *"Under this unified lens, PPO and recent variants such as DAPO, DPPO, and RIPO emerge naturally as special cases of GPPO"* [arXiv:2610.13015 p.2].

## Are They Interchangeable in Practice?

**No.** The GPPO paper explicitly demonstrates that the two dimensions are **both critical** and that different choices yield **significantly different performance**:

- The best GPPO instantiation (KL divergence with Atomic estimation) surpasses standard GRPO (TV-MC) by **+49.8% on math** and **+13.9% on coding** [arXiv:2610.13015 p.9].
- Even under the same MC estimator, switching from TV to KL improves math by 24.9% and code by 3.6% [arXiv:2610.13015 p.9].
- Estimator topology matters: averaged over four divergences, Atomic estimation improves over MC by 28.3% on math and 7.7% on code; Binary improves by 21.3% and 3.2% respectively [arXiv:2610.13015 p.10].
- The paper notes that *"divergence geometry is filtered through estimator topology rather than universally ranked"* — the interaction between the two dimensions determines outcomes [arXiv:2610.13015 p.9].

The unifying framework **explains why they differ** (different divergence geometries and estimator topologies induce different policy-update dynamics), not that they are equivalent. The empirical results confirm that PPO, GRPO, and DAPO occupy distinct, non-interchangeable positions in the design space.
```

## q025 — recorded 2/3, fresh re-judge 1/3 (DISAGREES with recorded)

Question: Deep Equilibrium Models find a fixed point instead of stacking layers. How is that different from looping a transformer, and which one gives you adaptive compute at test time?

- [SUPPORTED] DEQ directly solves for an equilibrium rather than specifying a finite depth.
- [MISSED] A finite looped transformer stack executes program operations.
- [MISSED] Length-generalizing looped transformers vary the iteration count.

Agent answer:

```
Based on the two papers in the corpus, here's the comparison:

## Deep Equilibrium Models (DEQ) — arXiv:1909.01377

- **Mechanism**: Directly solves for the fixed point `z* = f_θ(z*; x)` using **root-finding methods** (Broyden's quasi-Newton method), not by simple iteration. The forward pass is "any procedure that solves for this equilibrium point" (p.4), and they use `z[i+1] = z[i] - αB g_θ(z[i])` where `B` is a Jacobian inverse approximation (Eq. 6).
- **Equivalent to**: An infinite-depth weight-tied network, but the equilibrium is found *directly* rather than by iterating the layer.
- **Key advantage**: **Implicit differentiation** lets them backpropagate through the fixed point with **O(1) memory** (constant memory, equivalent to a single layer's activations) (p.2).
- **Test-time compute**: Determined by the **solver's convergence tolerance (ε)** and iteration limit, not by the input. The paper notes "runtime of DEQ depends strongly on the number of Broyden steps to reach the equilibrium" and "DEQs are typically slower than layer-based deep networks" (1.76× slower at inference on WikiText-103) (p.9, Table 4). There is no described mechanism for *input-adaptive* stopping at test time.

## Looped Transformers — arXiv:2409.15647

- **Mechanism**: Iteratively applies the **same decoder block** (weight-tied layers) via simple fixed-point iteration: `z[i+1] = f_θ(z[i]; x)`.
- **Adaptive compute at test time**: **Explicitly supported**. The paper describes two stopping rules (Section 4.3):
  1. **Oracle** — given the number of steps needed.
  2. **Maximum confidence** — stop when the model is confident about the output, computed per-sample (`B=1`) or per-batch (`B=N_test`) (Eq. 2, p.6).
- This allows **per-instance adaptive depth**: "the number of steps is chosen per sample, with Equation (2) where B = 1" (Figure 6 caption, p.17).
- Training uses supervision at varying depths to encourage the model to learn when to stop.

## Key Differences

| Aspect | DEQ | Looped Transformer |
|--------|-----|-------------------|
| **Fixed-point finding** | Root-finding (Broyden/quasi-Newton) | Simple iteration (repeated application) |
| **Training memory** | O(1) via implicit differentiation | O(depth) — stores activations per iteration |
| **Test-time compute control** | Solver tolerance ε (fixed, not input-adaptive) | **Adaptive: confidence-based stopping per sample** |
| **Adaptive compute at test time?** | **No** — iterations determined by solver convergence | **Yes** — explicit per-sample stopping criterion |

## Answer to Your Question

**Looped transformers give you adaptive compute at test time.** The paper explicitly designs and evaluates "adaptive depth at inference time" with a confidence-based stopping rule that can be applied per sample (arXiv:2409.15647, pp.6, 17). DEQs, by contrast, use a root solver whose iteration count is governed by a fixed tolerance ε, not by an input-dependent stopping criterion (arXiv:1909.01377, p.9).
```

## q026 — recorded 2/3, fresh re-judge 2/3 (agrees)

Question: RWKV and S4 are recurrent; looped transformers are recurrent in depth. What is recurrent over in each case — time, or depth — and why does that distinction matter for training parallelism?

- [SUPPORTED] RWKV uses time-parallel training despite sequence recurrence.
- [SUPPORTED] S4 vectorizes the sequence recurrence as convolution.
- [MISSED] Universal Transformer repeats depth refinements while processing positions in parallel.

Agent answer:

```
Now I have enough verified information from the papers. Let me synthesize the answer.

**Summary of what each model is recurrent over:**

| Model | Recurrent over | Evidence |
|-------|----------------|----------|
| **RWKV** | **Time (sequence length)** | "recurrent behavior is defined by the time-dependent update of the W KV vectors" [arXiv:2305.13048 p.4]; "time-sequential mode" for inference, "time-parallel mode" for training [arXiv:2305.13048 p.4] |
| **S4** | **Time (sequence length)** | Discrete SSM: "xk = Axk−1 + Buk ... a recurrence in xk" where k indexes time steps [arXiv:2111.00396 p.4]; "fast generation through its recurrence mode" [arXiv:2111.00396 p.7] |
| **Looped Transformers** | **Depth (layers)** | "loops a 1-layer transformer block for L times" [arXiv:2502.17416 p.12]; "depth via looping" [arXiv:2502.17416 p.13]; each loop applies the same layer repeatedly, creating recurrence across depth |

**Why the distinction matters for training parallelism:**

1. **Time-recurrent models (RWKV, S4)**: The sequential dependency runs along the *sequence dimension* (token t depends on token t−1). This prevents naive parallelization across time steps during training.
   - **RWKV** solves this with a dual-mode design: "time-parallel mode" for training (matrix multiplications parallelized like Transformers, O(BT d²)), while the recurrent WKV update requires a serial scan O(BT d) [arXiv:2305.13048 p.4].
   - **S4** solves this by using a **convolutional representation** for training: "The recurrent SSM (3) is not practical for training on modern hardware due to its sequentiality. Instead... (3) can actually be written as a discrete convolution" [arXiv:2111.00396 p.4]. Table 1 shows S4 training is "Parallel: Yes" while vanilla Recurrence is "Parallel: No" [arXiv:2111.00396 p.7]. S4 only uses recurrent mode for *inference* ("fast generation through its recurrence mode" [arXiv:2111.00396 p.7]).

2. **Depth-recurrent models (looped Transformers)**: The sequential dependency runs along the *layer dimension* (loop ℓ depends on loop ℓ−1). This is the same sequential dependency that exists in any deep Transformer (layer ℓ depends on layer ℓ−1). Training parallelism across depth is limited in both cases (pipeline parallelism is the standard remedy). The key difference is that looped Transformers **reuse weights** across loops, giving parameter efficiency without changing the fundamental depth-parallelism story. The paper notes looped models achieve "larger depth... with a limited parameter budget via looping" [arXiv:2502.17416 p.13].

**In short**: Time-recurrence forces a choice between sequential training (RNN-style) or a parallelizable reformulation (convolution/parallel-scan). Depth-recurrence is the standard constraint of deep networks; looping just reuses weights and doesn't introduce a new parallelism bottleneck beyond what deep Transformers already face.
```

## q031 — recorded 1/3, fresh re-judge 1/3 (agrees)

Question: FP4 All the Way trains a 7B model predominantly in FP4; DeepSeek-V3 trains a 671B model with FP8 mixed precision. What additional challenges does the FP4 paper address, and why does NVFP4 work in its experiments?

- [SUPPORTED] NVFP4 uses 16 E2M1 values sharing an E4M3 scale.
- [MISSED] The FP4 paper uses BF16 backward/update GEMMs in the final QAF phase.
- [MISSED] V3 also uses fine-grained scaling to address FP8 dynamic range.

Agent answer:

```
Based on my review of both papers, here is the comparison:

## Additional Challenges the FP4 Paper Addresses (Beyond DeepSeek-V3's FP8 Mixed Precision)

**1. Fully Quantized Training (FQT) vs. Mixed Precision**  
DeepSeek-V3 uses an **FP8 mixed precision framework** where "most compute-density operations are conducted in FP8, while a few key operations are strategically maintained in their original data formats" [arXiv:2412.19437 p.15]. Master weights and gradients for accumulation remain in FP32 [arXiv:2412.19437 p.18]. In contrast, **FP4 All the Way demonstrates the first fully quantized training** where **all three GEMMs (forward, backward, update) and all six quantization points (weights, activations, gradients in each pass) use FP4** [arXiv:2505.19115 p.4, p.8]. Table 2 explicitly contrasts this with prior work: [21] kept gradients in BF16; [19] kept weights/activations in BF16 [arXiv:2505.19115 p.8].

**2. FP4 Format Design Space (Block Size & Scale Format)**  
The paper systematically explores the full range of block sizes (8–128) and scale formats (E1M6 through E8M0) for FP4 (E2M1 data) [arXiv:2505.19115 p.3–4]. This is a new challenge at FP4 precision that doesn't exist at FP8.

**3. Rounding Mode Analysis with Theoretical Grounding**  
The paper provides a **theoretical analysis of stochastic rounding (SR) in quantized SGD**, proving that SR enables unbiased updates while deterministic rounding (RtN) introduces a persistent bias and irreducible error floor [arXiv:2505.19115 p.6]. It identifies a **critical threshold**: when the per-coordinate gradient magnitude falls below ~√3 × quantization noise standard deviation, training stagnates [arXiv:2505.19115 p.6, p.9]. This guides their **split rounding strategy** (SR for backward/update, RtN for forward) [arXiv:2505.19115 p.1, p.9].

**4. Quantization-Aware Finetuning (QAF) to Close the Gap**  
Because FP4 training leaves a small loss gap vs. BF16, they introduce a brief QAF phase where the forward pass stays in FP4 (preserving inference compatibility) while the backward pass switches to BF16 to boost the signal-to-noise ratio above the √3 threshold [arXiv:2505.19115 p.8–9].

---

## Why NVFP4 Works in Its Experiments

The paper identifies **NVFP4 (block size 16, scale format E4M3, data E2M1)** as optimal through empirical ablation [arXiv:2505.19115 p.3–4]:

| Design Choice | Finding |
|---------------|---------|
| **Block size 16** (vs. MXFP4's 32) | "Allows for finer-grained scaling adjustments"; smaller blocks yield modest accuracy gains with diminishing returns below 16 [arXiv:2505.19115 p.3, p.5 Fig. 2] |
| **Scale format E4M3** (vs. MXFP4's E8M0) | "Provides a balance between dynamic range and precision"; E4M3 and E3M4 achieve best results, while E1M6 "results in complete divergence" [arXiv:2505.19115 p.3–4, Fig. 1] |
| **Hardware alignment** | The chosen configuration "aligns with NVIDIA Blackwell's hardware decisions" [arXiv:2505.19115 p.9] |

In short: **finer-grained scaling (block 16) + a scale format with both exponent and mantissa bits (E4M3) = better outlier handling and dynamic range at 4-bit precision**, which the ablations confirm.
```

## q034 — recorded 3/4, fresh re-judge 3/4 (agrees)

Question: SmoothQuant enables W8A8; AWQ and GPTQ are mostly W4A16. Why is quantising activations harder than quantising weights, and which paper's trick addresses activations directly?

- [SUPPORTED] Large activation outliers make activation quantization difficult.
- [SUPPORTED] SmoothQuant moves quantization difficulty from activations to weights through equivalent rescaling.
- [SUPPORTED] AWQ targets weight-only quantization.
- [MISSED] GPTQ is a second-order weight quantization method.

Agent answer:

```
Based on the corpus, here's the answer:

## Why quantising activations is harder than quantising weights

The **SmoothQuant paper [arXiv:2211.10438]** explicitly states and analyses this:

1. **Activation outliers**: "The scale of outliers in activations is ∼100× larger than most of the activation values" (p.3). These outliers stretch the quantisation range, leaving only 2–3 effective quantisation levels for non-outlier channels under per-tensor quantisation (Figure 2, p.2).

2. **Weights are naturally easy to quantise**: "The weight distribution is quite uniform and flat, which is easy to quantize. Previous work has shown that quantizing the weights of LLMs with INT8 or even with INT4 does not degrade accuracy" (p.3).

3. **Hardware constraint**: Per-channel activation quantisation would solve the outlier problem (Table 1 shows it matches FP16 accuracy), but "per-channel activation quantization does not map well to hardware-accelerated GEMM kernels" (p.3) — the kernels require a single scale per tensor or per token, not per input channel.

## Which paper's trick addresses activations directly

**SmoothQuant [arXiv:2211.10438]** directly addresses activation quantisation difficulty with its **offline "smooth migration" trick**:

- It computes a per-channel smoothing factor `s_j = max(|X_j|)^α / max(|W_j|)^(1−α)` (Eq. 4, p.4) on a calibration set.
- It scales the activation channels down by `s_j` and the corresponding weight channels up by `s_j` **offline**: `Y = (X diag(s)⁻¹) · (diag(s) W) = X̂ Ŵ` (Eq. 3, p.4).
- After this, "the smoothed activation X̂ and the adjusted weight Ŵ are both easy to quantize" (Figure 2, p.2). The migration strength `α` (typically 0.5) balances the difficulty so both sides quantise cleanly to INT8, enabling **W8A8**.

## Contrast with AWQ and GPTQ

- **AWQ [arXiv:2306.00978]** and **GPTQ** (cited in multiple papers) are **weight-only** methods: they quantise weights to INT4/INT3 while **keeping activations in FP16 (W4A16 / W3A16)**. AWQ protects salient weight channels by observing activation magnitudes, but it does not quantise activations at all (p.1–2).
- SmoothQuant is the paper in this corpus whose **core contribution is making activation quantisation viable** via the offline smoothing trick, thereby achieving W8A8.
```

## q039 — recorded 2/3, fresh re-judge 2/3 (agrees)

Question: MetaGPT and ChatDev both use multiple agents with roles. What organises the agents in each — a standard operating procedure, or a chat-based software company — and what breaks when roles are fixed in advance?

- [SUPPORTED] MetaGPT uses SOPs for structured coordination.
- [SUPPORTED] ChatDev guides specialized agents through a chat chain.
- [MISSED] ChatDev permits a role reversal during communication.

Agent answer:

```
Based on the two papers, here is what organizes the agents in each framework and what happens when roles are fixed in advance.

---

### **MetaGPT — organized by Standardized Operating Procedures (SOPs)**

- **Organizing principle:** MetaGPT encodes **Standardized Operating Procedures (SOPs)** into prompts, using an “assembly line work model” to assign diverse roles to agents [arXiv:2308.00352 p.1, p.2].  
- **Role structure:** Each agent is initialized with a fixed role definition containing `name`, `profile` (domain expertise), `goal`, `constraints`, and `description` [arXiv:2308.00352 p.6, p.7]. In the software-development instantiation the roles are ProductManager, Architect, ProjectManager, and Engineer [arXiv:2308.00352 p.17].  
- **Coordination:** SOPs are translated into role-based action specifications and standardized output artifacts (e.g., PRDs, technical designs) that constrain LLM behavior and enforce procedural knowledge [arXiv:2308.00352 p.2, p.10].

### **ChatDev — organized by a chat-powered software company with a chat chain**

- **Organizing principle:** ChatDev is a **“chat-powered software-development framework”** where agents with social roles (requirements analysts, programmers, test engineers) collaborate through a **chat chain** that breaks each waterfall phase (design, coding, testing) into sequential subtasks [arXiv:2307.07924 p.1, p.3].  
- **Role structure:** Roles are instantiated via “inception prompting” — symmetric instructor/assistant system prompts (`PI`, `PA`) that cover subtask objectives, specialized roles, communication protocols, and termination conditions [arXiv:2307.07924 p.4].  
- **Coordination:** Agents communicate in automated multi-turn loops per subtask, with a **communicative dehallucination** mechanism that makes agents request more details before responding [arXiv:2307.07924 p.2, p.3].

---

### **What breaks when roles are fixed in advance**

#### **MetaGPT (ablation: progressively removing Architect, ProjectManager, ProductManager)**
- With **all four roles**: near-perfect executability, highest lines of code, fewest revisions [arXiv:2308.00352 p.17, Table 4–5].  
- **Removing Architect or ProjectManager** (3 roles): moderate drop in code lines (e.g., −29/−14 for Brick Breaker, −33/−47 for Gomoku) and 1–2 extra revisions, but **executability largely preserved** [arXiv:2308.00352 p.17].  
- **Only Engineer (1 role)**: **complete failure** (executability “F”) [arXiv:2308.00352 p.18, Table 4–5].  
- **Stated limitations of the fixed-role/SOP approach**: occasionally references non-existent resource files (images, audio) and invokes undefined/unimported classes or variables during complex tasks, attributed to LLM hallucination amplified by multi-agent interaction [arXiv:2308.00352 p.18].

#### **ChatDev (ablation: removing roles from system prompts entirely)**
- **Removing all role assignments** (the `⧹Roles` ablation) causes **the most substantial performance drop** across every metric [arXiv:2307.07924 p.7]:
  - Quality: 0.3953 → 0.2212  
  - Executability: 0.8800 → 0.5800  
  - Consistency: 0.8021 → 0.7385  
  - Completeness: 0.5600 → 0.5400  
- The paper contrasts ChatDev’s **cooperative communication** (agents “autonomously proposing and continuously refining source code”) with MetaGPT’s **“merely delivering responses based on human-predefined instructions”**, implying that fixed, rigid role instructions limit adaptability [arXiv:2307.07924 p.6].  
- **Stated limitations of the chat-company approach**: agents often implement simple logic (low information density), struggle without detailed requirements, evaluation of general-purpose software is hard, and multi-agent interaction costs more tokens/time than single-agent baselines [arXiv:2307.07924 p.9].

---

### **Summary**

| Framework | Organizing metaphor | Role fixation mechanism | Key failure mode when roles are fixed |
|-----------|---------------------|-------------------------|----------------------------------------|
| **MetaGPT** | **SOPs / assembly line** | Role classes with profile/goal/constraints encoded in prompts | Hallucinated resources / undefined symbols; moderate degradation when non-Engineer roles removed, total failure with only Engineer |
| **ChatDev** | **Chat-powered software company / chat chain** | Inception prompting (instructor/assistant system prompts per subtask) | **Largest performance drop** when roles removed entirely; agents produce simplistic logic without role guidance |

Both papers show that **some role structure is essential** (no roles → failure), but they differ in *how* roles are used: MetaGPT bakes SOPs into fixed role definitions up front, while ChatDev uses roles to steer multi-turn chat within a chain-structured workflow.
```

## q040 — recorded 2/3, fresh re-judge 2/3 (agrees)

Question: OSWorld tests computer use in a real OS; τ-bench tests tool use with a simulated user. What can each one catch that the other cannot, and which failure mode matters more for a coding agent like OpenHands?

- [SUPPORTED] OSWorld covers real desktop/web apps, OS file I/O and multi-app workflows.
- [SUPPORTED] τ-bench uses simulated user interaction with API tools and policies.
- [MISSED] τ-bench compares the ending database with its goal state.

Agent answer:

```
Based on the corpus, I can now provide a detailed comparison grounded in the papers' own descriptions.

## What Each Benchmark Catches That the Other Cannot

### OSWorld (arXiv:2404.07972)
**Environment**: Real operating systems (Ubuntu, Windows, macOS) via VMs with snapshot/reset.  
**Tasks**: 369 real-world computer tasks spanning web/desktop apps, OS file I/O, and multi-app workflows through both GUI and CLI.  
**Unique failure modes it catches**:
- **GUI grounding**: "primarily struggling with GUI grounding and operational knowledge" — agents must locate and act on visual elements in real application windows (Chrome, VSCode, GIMP, file manager, etc.) [p.1, p.17]
- **Operational knowledge**: Knowing how to accomplish tasks in real applications (e.g., "right-clicking and clicking with the ctrl key held to select items" — limitations in prior environments imposed "an upper bound on agent learning capabilities") [p.6]
- **Cross-application / multi-app workflows**: Tasks requiring coordination across multiple applications and interfaces (e.g., Chrome + file manager + spreadsheet) [p.2, p.6]
- **Real OS file I/O and system-level interactions**: Actual file system, clipboard, window management, OS-level shortcuts [p.2, p.6]
- **Vision-language grounding in noisy, verbose real UIs**: "source code often tends to be verbose, non-intuitive, and filled with noise… making multi-modality or even vision-only perception a must" [p.17]

**Human vs. model gap**: Humans achieve 72.36%; best model 12.24% [p.1].

---

### τ-bench (arXiv:2406.12045)
**Environment**: Simulated databases + API tools + **LM-simulated user** (POMDP formulation).  
**Tasks**: Customer-service domains (τ-retail, τ-airline) with domain-specific policy documents.  
**Unique failure modes it catches**:
- **Consistency / reliability across stochastic user behavior**: pass^k metric measures whether the agent succeeds across k i.i.d. trials with different user phrasing/behavior. gpt-4o achieves pass^1 ~61% (retail) / ~35% (airline) but pass^8 < 25% (retail) [p.1, p.2]
- **Rule/policy following under partial observability**: Agent must adhere to a domain-specific policy document while interacting with a user who may not know the rules (e.g., "reject the user request… following domain policies and propose a new solution") [p.2]
- **Human-in-the-loop interaction & communication**: "collate and convey all required information from/to users through multiple interactions" [p.2]
- **Long-context reasoning over complex databases, rules, and user intents** [p.2]
- **Robustness to conversation flow variations** that should not change the outcome [p.1]

---

## Which Failure Mode Matters More for a Coding Agent Like OpenHands?

**OpenHands** (arXiv:2407.16741) is explicitly "a platform for the development of powerful and flexible AI agents that interact with the world in similar ways to those of a human developer: by writing code, interacting with a command line, and browsing the web" [p.1]. Its evaluation suite (Table 2) centers on:
- **Software engineering**: SWE-Bench (fixing GitHub issues), HumanEvalFix, ML-Bench, etc.
- **Web browsing**: WebArena, MiniWoB++
- **Miscellaneous assistance**: GAIA, GPQA, **AgentBench (listed as "Operating system interaction (bash)")**, MINT, etc.

**OSWorld-type failures are more central to OpenHands' core use case** because:
1. **Real OS interaction is the native habitat**: OpenHands agents execute bash commands, edit files, run programs, and browse the web in a sandboxed environment — exactly the GUI/CLI/file-I/O/multi-app workflows OSWorld tests [p.1, p.5].
2. **Software engineering is inherently multi-app**: Fixing a GitHub issue (SWE-Bench) requires coordinating editor/IDE, terminal, browser (documentation, StackOverflow), git, and test runners — the cross-application workflows OSWorld captures [p.2, p.6 of OSWorld; p.7-8 of OpenHands].
3. **GUI grounding and operational knowledge in real tools** (VSCode, Chrome, terminal) are prerequisites for the "generalist digital agent" OpenHands targets [p.6 of OpenHands; p.1, p.17 of OSWorld].

**τ-bench-type failures (consistency, policy following, user interaction) are also relevant** — coding agents must follow coding standards, interpret ambiguous human requirements, and behave reliably across rephrased requests — but they are **secondary** in the OpenHands paper's own evaluation priorities, which emphasize autonomous task completion in software environments over simulated user dialogue. The OpenHands benchmark suite does not include τ-bench or any user-simulation benchmark; its closest "OS interaction" benchmark is AgentBench (bash only), not the full GUI+CLI+multi-app scope of OSWorld.

**Bottom line**: For a coding agent like OpenHands, **OSWorld's failure modes (GUI grounding, operational knowledge, real OS multi-app workflows) matter more** because they directly block the agent's ability to operate in the real development environments the platform is built for. τ-bench's failure modes become critical when the agent is deployed as a conversational assistant to human developers, but they are not the primary bottleneck the OpenHands paper identifies or measures.
```

## q041 — recorded 3/4, fresh re-judge 3/4 (agrees)

Question: ToolLLM and WebArena both give agents external environments. What is the environment in each, and why is tool-use accuracy not the same as task success?

- [MISSED] ToolLLM collects 16,464 real REST APIs from 49 categories.
- [SUPPORTED] ToolLLM pass rate measures whether an instruction is completed.
- [SUPPORTED] WebArena provides functional websites across four domains.
- [SUPPORTED] WebArena evaluates completed tasks by functional correctness.

Agent answer:

```
Based on the two papers, here's the comparison:

## ToolLLM (arXiv:2307.16789)

**Environment:** ToolBench — a dataset/framework providing **16,464 real-world REST APIs** from RapidAPI across **3,451 tools** (e.g., streaming availability, IMDB search, flight booking). The agent interacts by making actual API calls and receiving real responses. The framework also includes an API retriever to recommend relevant APIs for a given instruction.

**Evaluation:** Two metrics — **Pass Rate** (proportion of instructions completed within budget) and **Win Rate** (pairwise comparison of solution paths by a ChatGPT-based evaluator, ToolEval, on criteria: information richness, factuality, reasoning). The paper notes that "evaluation for tool learning is far more intricate than traditional tasks… there may exist infinite 'correct' solution paths for each instruction" and even human experts disagree on which path is better [arXiv:2307.16789 p.6, p.16].

## WebArena (arXiv:2307.13854)

**Environment:** A **self-hosted, fully interactive web environment** comprising **four operational web applications** — online shopping (e-commerce), discussion forums (Reddit-like), collaborative software development (GitLab-like), and business content management (CMS) — plus utility tools (map, calculator, scratchpad) and knowledge bases (Wikipedia, domain-specific manuals) [arXiv:2307.13854 p.1–2].

**Evaluation:** **Functional correctness of task completion** — the evaluator verifies the concrete end state (e.g., repository contents, posted messages, purchased items) rather than comparing action sequences. The best GPT-4 agent achieves only **14.41% end-to-end task success rate** vs. human **78.24%** [arXiv:2307.13854 p.1, p.2].

---

## Why tool-use accuracy ≠ task success

Both papers identify the same fundamental gap, from different angles:

1. **Multiple valid paths to the same goal**  
   - ToolLLM: "there may exist infinite 'correct' solution paths for each instruction" — an agent can use different APIs or different call orders and still succeed, so measuring *which* APIs were called (tool-use accuracy) does not capture whether the task was solved [arXiv:2307.16789 p.16].  
   - WebArena: Their evaluation "accommodate[s] a range of potential valid paths to achieve the same goal, which is a ubiquitous phenomenon in sufficiently complex tasks" and is "more reliable… than comparing the textual surface-form action sequences" [arXiv:2307.13854 p.2].

2. **Correct actions can still yield task failure**  
   WebArena's error analysis shows that 50% of failures are due to **misinterpreting intent** (e.g., returning distance when time was asked), **incomplete answers** (e.g., providing only name when name+email required), and **incomplete executions** (e.g., partially filling a form) — cases where individual actions may be valid but the final goal is not met [arXiv:2307.13854 p.7].

3. **Tool-use accuracy measures local correctness; task success measures global outcome**  
   ToolLLM's Pass Rate only checks "whether an instruction is completed or not, instead of how well it is completed" — hence the separate Win Rate to compare solution quality [arXiv:2307.16789 p.16]. WebArena explicitly evaluates the **final environment state**, not the action trace.

In short: **Tool-use accuracy** asks "did the agent call the right APIs / take the right actions?" **Task success** asks "did the user's actual goal get achieved in the environment?" The two diverge because real-world tasks admit many valid action sequences, and because locally correct actions can still miss the global goal.
```

## q043 — recorded 2/3, fresh re-judge 2/3 (agrees)

Question: RLM outperformed compaction, CodeAct, and Claude Code on GPT-5 across four long-context tasks. What is "compaction" here, and why would recursion beat it?

- [SUPPORTED] Compaction repeatedly summarizes the context once a length threshold is exceeded.
- [SUPPORTED] RLM programmatically inspects and recursively processes prompt snippets.
- [MISSED] CodeAct represents actions as executable Python.

Agent answer:

```
Based on the paper **arXiv:2512.24601** ("Recursive Language Models"), here is what "compaction" means in this context and why recursion (RLMs) beats it.

---

### What "compaction" is

The paper defines the **compaction agent** as an iterative baseline that compresses context by summarization when the context window fills up:

> **Compaction agent.** Following Sun et al. [2025], Wu et al. [2025], Yu et al. [2025], we consider an iterative agent that compacts the context as it is filled. For example, given a corpus of documents, it will iteratively accumulate the documents and summarize when full. In cases where a single document exceeds the model window, the agent will chunk the document and iteratively compact it.  
> — [arXiv:2512.24601 p.5]

The appendix elaborates:

> The summarization agent baseline follows the scaffolds presented in Sun et al. [2025], Wu et al. [2025], Yu et al. [2025], mimicking how contexts are typically compressed in a multi-turn setting in agents like Claude Code [Anthropic, 2025]. In an iterative fashion, the agent is given inputs until its context is full, at which point it is queried to summarize all relevant information and continue. If the agent is given a context in a single step that is larger than its model context window, it chunks up this context and performs the summarization process over these chunks.  
> — [arXiv:2512.24601 p.23–24]

For the GPT-5 experiments, because applying this strategy to millions of tokens is extremely expensive, the authors used **GPT-5-nano for compaction** and **GPT-5 for the final answer** [arXiv:2512.24601 p.5, p.24].

---

### Why recursion (RLMs) beats compaction

The paper identifies a fundamental limitation of compaction:

> Unfortunately, compaction is rarely expressive enough for tasks that require dense access throughout the prompt. It presumes that some details that appear early in the prompt can safely be forgotten to make room for new content.  
> — [arXiv:2512.24601 p.2]

In contrast, **RLMs offload the entire prompt as a variable in a persistent REPL environment** and let the model write code that **symbolically manipulates** the prompt, **recursively sub-calling** smaller LMs on slices of the input as needed:

> A key characteristic of RLMs is offloading the context as a variable in an environment E that the model can interact with. … On information-dense tasks like OOLONG or OOLONG-Pairs, we observed several cases where programmatic recursive LM sub-calling is necessary. In §5, we see RLM(Qwen3-Coder) perform the necessary semantic transformation line-by-line through recursive sub-calls, while the ablation without sub-calls is forced to use keyword heuristics to solve these tasks.  
> — [arXiv:2512.24601 p.7]

The empirical gap is dramatic on the information-dense **OOLONG-Pairs** task (which requires aggregating over all pairs of entries):

| Method | OOLONG-Pairs Score |
|--------|-------------------|
| Compaction agent (GPT-5-nano + GPT-5) | **0.1** |
| RLM(GPT-5, depth=3) | **76.0** |
| RLM(GPT-5, depth=1) | **58.0** |
| — [arXiv:2512.24601 p.6, Table 1] |

The paper summarizes the overall result:

> RLM(GPT-5) outperforms … compaction, CodeAct, and Claude Code … by a median of **130% against CodeAct with sub-calls, and 13% against Claude Code** across four diverse long-context tasks while having comparable cost.  
> — [arXiv:2512.24601 p.1]

---

### In short

- **Compaction** = iterative summarization/chunking that **discards fine-grained details** once the context window is full.  
- **Recursion (RLMs)** = keeping the full prompt in an external REPL, letting the model **programmatically decompose** it and **recursively query sub-LMs** on precise slices, preserving all information needed for dense reasoning tasks.  

This is why RLMs win on tasks like OOLONG-Pairs where *every* detail matters and summarization loses the signal.
```

## q046 — recorded 1/2, fresh re-judge 1/2 (agrees)

Question: StreamingLLM uses attention sinks; Infini-attention uses compressive memory. What is kept in each, and which one would you pick for an agent that must remember a 10M-token repo?

- [SUPPORTED] StreamingLLM retains initial sink tokens and recent tokens.
- [MISSED] Infini-attention combines compressive memory with local and long-term attention.

Agent answer:

```
Based on my reading of both papers, here's the comparison:

## What each method keeps

**StreamingLLM (arXiv:2309.17453)** keeps two components in its KV cache [p.5]:
1. **Attention sinks** — the KV states of the first **4 initial tokens** (they find 4 suffices; 1–2 does not fully recover perplexity)
2. **Rolling KV Cache** — the KV states of the **most recent tokens** (e.g., 1020 recent tokens in their main experiments, for a total cache of ~1024 tokens)

Everything between the initial 4 tokens and the recent window is **evicted**. The paper demonstrates stable language modeling up to **4 million tokens** [p.1], but at any given step the model only attends to ~1K tokens (4 sinks + recent window).

**Infini-attention (arXiv:2404.07143)** keeps a **compressive memory** [pp.1, 4–5]:
- An **associative matrix** M ∈ ℝ^(d_key × d_value) and a **normalization vector** z ∈ ℝ^(d_key) — a **fixed, bounded number of parameters** that does not grow with sequence length
- This memory stores **bindings of key and value states** (K, V) from all past segments via an update rule: M_s ← M_{s-1} + σ(K)^T V (or a delta-rule variant) [p.5]
- Retrieval uses the query: A_mem = σ(Q) M_{s-1} / σ(Q) z_{s-1} [p.4]
- The paper demonstrates scaling to **1M tokens** with a 1B model (passkey retrieval) [p.7] and **500K-length book summarization** with an 8B model [p.9], with a claimed **114× compression ratio** in memory size [p.2]

## Which to pick for a 10M-token repo

**Infini-attention** is the appropriate choice.

- StreamingLLM's cache is a **fixed-size sliding window** (~1K tokens). For a 10M-token repository, only the most recent ~1K tokens (plus 4 initial tokens) would be accessible at inference time; the vast majority of the repo would be permanently evicted.
- Infini-attention's compressive memory has **bounded, constant size** regardless of sequence length and is explicitly designed to **compress the entire history** into a fixed parameter matrix. The paper states: "compressive memory primarily maintains a fixed number of parameters to store and recall information with a bounded storage and computation costs" [p.1] and demonstrates effective retrieval at 1M tokens [p.7].

Therefore, only Infini-attention can plausibly retain compressed information from a 10M-token repository within a fixed memory budget.
```

## q049 — recorded 3/4, fresh re-judge 2/4 (DISAGREES with recorded)

Question: Post-train a small Qwen model for this agent. You have three levers: Deletion Tuning, GRPO with a verifiable reward, and FP8 training. What would each lever change, what would they conflict on, and in what order would you apply them?

- [SUPPORTED] Deletion Tuning learns a binary mask over transformer gate projections.
- [MISSED] Deletion Tuning was evaluated under GRPO, SFT and SDFT.
- [SUPPORTED] GRPO uses a group reward baseline.
- [MISSED] DeepSeek-V3 uses FP8 mixed precision for compute-heavy operations.

Agent answer:

```
Based on the corpus, I can now give you a detailed answer about the three levers for post-training a small Qwen model.

---

### 1. What each lever changes

| Lever | What it changes | Key corpus evidence |
|-------|----------------|---------------------|
| **Deletion Tuning** | **Parameterization**: Replaces weight updates with a *binary mask* over gate-projection weights. Only ~0.03–0.05% of weights are zeroed; the rest stay at their pretrained values. The adapter is just the mask (hundreds–thousands× smaller than FFT checkpoints, smaller than LoRA r=1). Forgets far less: prior-task accuracy stays near base level under GRPO, while FFT/LoRA/MTH lose up to 5.4 pts. Matches FFT at scale (Qwen14B, Qwen3-30B-A3B MoE) on GSM8K/SimpleRL-Zoo. | [arXiv:2611.10866 pp.1–2, 7–8, 12] |
| **GRPO with verifiable reward** | **Training objective/algorithm**: Group Relative Policy Optimization for RL with verifiable rewards (RLVR). Samples a group of outputs per prompt, computes *group-relative advantages* (no critic), and optimizes a clipped PG objective with a KL penalty to a reference policy. Reward is binary: α if the answer is verifiably correct, 0 otherwise. Used in the Deletion Tuning paper's main GRPO runs (SimpleRL-Zoo setup on Qwen7B/14B/30B-A3B). | [arXiv:2402.03300 p.13; arXiv:2411.15124 pp.31, 34; arXiv:2611.10866 pp.2, 7–8] |
| **FP8 training** | **Numerical precision & system stack**: Mixed-precision framework that uses FP8 (S1E4M3 or S1E5M2) for GEMM compute, activations, gradients, optimizer states, and collective communication. Master weights kept in FP16 (with tensor scaling) or FP32. Yields 29–39% memory reduction, 63–65% communication reduction, 27–37% speedup on H100. Validated on pre-training, SFT, and RLHF (PPO) at 7B–175B scales with no hyper-parameter changes. | [arXiv:2310.18313 pp.2–3, 6–7, 10; arXiv:2412.19437 pp.15–16; arXiv:2505.19115 p.1] |

---

### 2. Where they conflict

| Conflict | Explanation |
|----------|-------------|
| **Mask-logit precision vs. FP8 quantization** | Deletion Tuning keeps *one logit per masked weight* (the mask parameters) and updates them by gradient descent. The paper notes this uses "less training memory than FFT but more than LoRA" [arXiv:2611.10866 p.12]. FP8 training wants to quantize *all* optimizer states and gradients to FP8 (or BF16 for master weights) [arXiv:2310.18313 p.6]. The mask logits are a new set of parameters that would need to be kept in higher precision (FP32/FP16) for stable binary-mask learning; quantizing them to FP8 (max normal 448 for E4M3, 57k for E5M2 [arXiv:2310.18313 p.20]) risks underflow/overflow and unstable mask convergence. |
| **GRPO gradient variance + FP8 dynamic range** | GRPO's group-relative advantage estimation produces *high-variance, sparse* updates (reward is 0 or α). [arXiv:2503.24290 p.19] shows GRPO suffers severe instability (reward collapse, repetition) around 240 steps vs. PPO. FP8's narrow dynamic range (especially E4M3) amplifies gradient underflow/overflow on these sparse, spiky updates, likely worsening instability. |
| **Fine-grained quantization granularity vs. sparse mask updates** | FP8 frameworks use tile-wise (1×128) activation scaling and block-wise (128×128) weight scaling [arXiv:2412.19437 p.16]. Deletion Tuning's mask updates are *extremely sparse* (<0.05% of weights changed [arXiv:2611.10866 p.17]). The quantization scales computed over dense tiles/blocks may not adapt well to the few active mask-logit gradients, causing quantization error on the very parameters that drive learning. |
| **Verifiable-reward sparsity + FP8 communication** | GRPO with verifiable rewards yields binary rewards (0/α) [arXiv:2411.15124 p.31]. FP8 all-reduce communicates 8-bit gradients [arXiv:2310.18313 p.10]. The combination means most gradient elements are zero or near-zero; communicating them in FP8 adds overhead without benefit, and the few non-zero gradients (from correct samples) must survive FP8 quantization. |
| **Memory-pressure mismatch** | Deletion Tuning's main memory cost is the mask logits (one per weight). FP8's main memory win is quantizing *model weights, optimizer states, and gradients*. For a small Qwen model, the mask logits may dominate memory, so FP8's optimizer-state savings (62% reduction [arXiv:2310.18313 p.10]) matter less, while the logit-precision requirement remains. |

---

### 3. Recommended order of application

**1. Deletion Tuning (parameterization choice)**  
Define the trainable parameters: a binary mask over gate projections, initialized from a Wanda prior, with one logit per weight. This fixes *what* gets updated. The base model weights stay frozen in BF16/FP16.

**2. GRPO with verifiable reward (algorithm choice)**  
Define the loss and update rule on those mask logits: group sampling, group-relative advantage, clipped PG objective, KL penalty to reference policy, binary verifiable reward. This fixes *how* the mask logits are optimized.

**3. FP8 mixed-precision training (system/backend choice)**  
Wrap the above in an FP8 training framework:
- Keep **mask logits in FP32 (or FP16 with tensor scaling)** — do *not* quantize them to FP8.
- Quantize **activations, gradients, and optimizer states for the frozen base model** (if any gradients flow through it; Deletion Tuning only backprops through the mask, so base-model activations/gradients are the main FP8 targets).
- Use FP8 all-reduce for gradient synchronization.
- Apply fine-grained quantization (tile/block scaling) to base-model activations/weights; use per-tensor or per-channel scaling for the mask logits.

**Why this order?**  
- Deletion Tuning and GRPO are *methodological* choices (what/ how to learn). FP8 is a *system* choice (numeric format). You must know the parameterization and algorithm before deciding which tensors can be safely quantized.
- Applying FP8 first would force you to quantize mask logits prematurely, risking the very mechanism (binary-mask learning) that makes Deletion Tuning work.
- GRPO's instability [arXiv:2503.24290 p.19] means you should validate the Deletion Tuning + GRPO combination in BF16/FP16 *before* adding FP8's numerical noise.

---

### 4. Practical checklist for a small Qwen model

| Step | Action | Corpus-backed rationale |
|------|--------|-------------------------|
| 1 | Implement Deletion Tuning mask over Qwen's gate projections (one logit/weight). Initialize with Wanda prior. | [arXiv:2611.10866 pp.2, 11] |
| 2 | Implement GRPO (group size G, clip ε, KL β) with verifiable reward (α for correct, 0 otherwise). Use SimpleRL-Zoo prompts. | [arXiv:2402.03300 p.13; arXiv:2611.10866 p.7] |
| 3 | Train in BF16/FP16 first. Verify mask sparsity stays <0.05% and validation accuracy matches FFT. | [arXiv:2611.10866 pp.7, 17] |
| 4 | Enable FP8: quantize base-model activations/gradients (tile/block scaling), keep mask logits + their optimizer states in FP32/FP16. Use FP8 all-reduce. | [arXiv:2310.18313 pp.6–7; arXiv:2412.19437 pp.15–16] |
| 5 | Monitor GRPO instability metrics (truncate rate, repeat score) — FP8 may worsen them. If unstable, increase KL β or revert mask logits to FP32. | [arXiv:2503.24290 p.19] |
| 6 | Expect 27–37% speedup, 29–39% memory reduction *on the base-model tensors*; mask-logit memory unchanged. | [arXiv:2310.18313 pp.2–3, 10] |

---

### Bottom line
- **Deletion Tuning** changes *what* you optimize (a tiny binary mask).
- **GRPO with verifiable reward** changes *how* you optimize it (group-relative RL on sparse binary rewards).
- **FP8 training** changes *the numeric substrate* (8-bit compute/communication for the frozen backbone).

**Apply in that order.** The main conflict is **mask-logit precision vs. FP8 quantization** — keep the logits in FP32/FP16. The second conflict is **GRPO's instability + FP8's narrow dynamic range** — validate in higher precision first, then add FP8 carefully.
```

## q050 — recorded 1/3, fresh re-judge 3/3 (DISAGREES with recorded)

Question: Using TokenGate, DAPO, and CodeAct as examples of cheaper attention, reasoning RL, and agent harnesses, respectively, which trend would you prioritize for a literature-review agent over 100 papers, and which would you prioritize least? What evidence and workload assumptions support your ranking?

- [SUPPORTED] TokenGate uses learnable pruning for efficient prefill.
- [SUPPORTED] DAPO introduces decoupled clipping and dynamic sampling.
- [SUPPORTED] CodeAct changes the action representation to executable Python.

Agent answer:

```
Based on the three papers and the workload of a literature-review agent over 100 papers, here is my ranking with evidence:

---

### **Priority Ranking**

| Rank | Trend | Paper | Rationale |
|------|-------|-------|-----------|
| **1 (Highest)** | **Cheaper attention (TokenGate)** | [arXiv:2610.26754] | Directly attacks the dominant cost: long-context prefill over 100 papers |
| **2** | **Agent harness (CodeAct)** | [arXiv:2402.01030] | Provides the executable action space, self-debugging, and tool integration needed to *build* the agent |
| **3 (Lowest)** | **Reasoning RL (DAPO)** | [arXiv:2512.07611] | DAPO’s signature innovation (Dynamic Sampling) adds ~25% compute with no accuracy gain; reasoning gains are available from simpler GRPO/PPO |

---

### **Evidence & Workload Assumptions**

#### **Workload profile of a literature-review agent over 100 papers**
- **Repeated long-context reads**: Each query may require scanning multiple 10k–100k-token papers (abstracts, methods, tables).
- **Multi-pass retrieval**: Search → read → verify → cite loops mean the same contexts are re-prefilled many times.
- **Tool use**: The agent must invoke search, read specific sections, extract numbers, and format citations.
- **Synthesis**: Final answer requires reasoning over retrieved evidence, but the *volume* of reading dwarfs the reasoning depth per token.

---

#### **1. TokenGate — Highest Priority**  
**Paper**: [arXiv:2610.26754]  
**What it delivers for this workload**:
- **1.4–11.3× faster TTFT** and **1.5–3.4× lower peak prefill memory** at *no accuracy degradation* vs. full-context baseline [p.2].
- **Up to 6.4× faster prefill and 2× lower memory** vs. next-best token-pruning baseline [p.2].
- **Training overhead comparable to LoRA** — can adapt an existing model cheaply [p.3].
- **Works on hybrid-attention models** (e.g., Qwen3.5-2B: 3.8× TTFT reduction) [p.2].

**Why it wins**: The literature-review agent’s *primary bottleneck* is prefill compute/memory across hundreds of long-context forward passes. TokenGate reduces that bottleneck by an order of magnitude with a drop-in adapter and near-zero training cost. No other trend touches the dominant cost factor as directly.

---

#### **2. CodeAct — Second Priority**  
**Paper**: [arXiv:2402.01030]  
**What it delivers for this workload**:
- **Unified executable Python action space** — replaces brittle JSON/text tool calls [p.1, p.3].
- **Up to 20% higher success rate** on tool-use benchmarks (API-Bank) vs. text/JSON formats [p.1].
- **Self-debugging via interpreter errors** — critical for reliable multi-step retrieval/verification loops [p.5].
- **CodeActInstruct dataset**: 3.8×/3.5× more trajectories, 5×/19× more tokens than AgentInstruct/FireAct; yields **24% and 119% relative improvement** over those baselines [p.7].

**Why it’s second**: You *need* an agent harness to build the literature-review agent. CodeAct provides the most robust, general-purpose foundation (Python interpreter, self-debug, rich tool composition). But it’s an *enabling framework* — it doesn’t reduce the per-paper reading cost that TokenGate does.

---

#### **3. DAPO — Lowest Priority**  
**Paper**: [arXiv:2512.07611]  
**What the paper actually finds**:
- **Dynamic Sampling (DAPO’s key innovation) does not improve accuracy**; best DAPO results are *with DS disabled* [p.1, p.7, p.19].
- **DS increases computation time by ~25%** with no benefit [p.19].
- **Larger group size (G=8 vs. G=2) helps both GRPO and DAPO** — this is a GRPO property, not DAPO-specific [p.19].
- **Token-level loss aggregation in DAPO yields longer responses** than GRPO’s sample-level, but no clear quality win is shown [p.19].
- All three RL methods (PPO, GRPO, DAPO) beat the base model on reasoning benchmarks [p.1, p.17].

**Why it’s last**: For a literature-review agent, *reasoning quality* matters for synthesis, but:
- The reasoning gains come from **RL fine-tuning in general** (GRPO/PPO work too), not DAPO’s specific additions.
- DAPO’s flagship component (Dynamic Sampling) is **net negative** (extra compute, no accuracy gain).
- Training RL policies is **expensive and unstable** vs. TokenGate’s LoRA-cost adaptation or CodeAct’s supervised instruction tuning.
- The agent’s reasoning load (synthesizing ~10–20 retrieved passages per answer) is modest compared to the *reading* load; a well-tuned base model + good retrieval (enabled by TokenGate + CodeAct) likely suffices.

---

### **Summary**
- **TokenGate** attacks the *quantitative bottleneck* (100× long-context prefill) with 1.4–11.3× speedup and 1.5–3.4× memory reduction at LoRA-level training cost.
- **CodeAct** provides the *qualitative foundation* (reliable tool use, self-debug, Python ecosystem) to build the agent loop.
- **DAPO** adds training complexity and compute for a component (Dynamic Sampling) that its own paper shows is ineffective; reasoning gains are available from simpler RL variants.
```

## q057 — recorded 1/2, fresh re-judge 1/2 (agrees)

Question: Looped Transformers as Programmable Computers claims a constant-depth network can emulate a computer; standard scaling says deeper models are more capable. Reconcile these.

- [SUPPORTED] Programmable Computers constructs weights and repeatedly executes a transformer.
- [MISSED] Adaptive looping improves length generalization on the studied tasks.

Agent answer:

```
Now I have a clear picture from both papers. Let me provide the reconciliation.

---

**Reconciliation: There is no contradiction — the two claims operate at different levels of "depth."**

### 1. What Giannou et al. (2023) actually show
- A **13-layer** transformer (constant *per-iteration* depth) placed in a **loop** can emulate a universal computer [arXiv:2301.13196 p.1, p.3].
- The input sequence acts as a "punchcard" holding both the program (instructions) and memory.
- Each loop iteration executes **one instruction** (or a small fixed set of operations) [arXiv:2301.13196 p.21, p.32].
- **Total effective depth = 13 layers × number of loop iterations**. The number of iterations scales with the program length (e.g., T steps of power iteration, SGD, etc.) [arXiv:2301.13196 p.32, p.35].

So the network is *not* constant-depth in the sense of total sequential computation — it achieves arbitrary depth through **recurrence** (looping), not through a deep feedforward stack.

### 2. What standard scaling laws say
- Scaling laws (Kaplan et al. 2020; Hoffmann et al. 2022) find that performance depends strongly on **model size (parameters)** and **effective depth** (number of sequential computational steps) [arXiv:2502.17416 p.1].
- Ye et al. (2024) note that for reasoning, **depth is crucial** because reasoning requires "multi-step compositional thinking" [arXiv:2502.17416 p.1].
- Deeper (non-looped) models provide more sequential steps by having more unique layers.

### 3. The reconciliation (explicitly made in the later paper)
The 2025 looped-models paper (2502.17416) directly bridges the two views:
- **"Looped models are perfectly suited for this, where the same [layers] can be reused... looped models can solve the problem with best known depth"** [arXiv:2502.17416 p.1].
- **"Looped and non-looped models exhibit scaling behavior that depends on their effective depth, akin to the inference-time scaling of chain-of-thought (CoT) reasoning"** [arXiv:2502.17416 p.9].
- Empirically, a 4-layer model looped L times (effective depth 4L) matches or exceeds a 4L-layer non-looped model on reasoning tasks, **with 4× fewer parameters** [arXiv:2502.17416 p.9, Figure 3].

### Summary
| Aspect | Standard Deep Transformer | Looped Transformer (Giannou et al.) |
|--------|---------------------------|-------------------------------------|
| **Per-iteration depth** | Grows with model size (e.g., 126 layers for Llama 3 405B) | **Constant** (13 layers) |
| **Total sequential steps** | = number of layers | = 13 × number of loop iterations |
| **Parameters** | Grow with depth | **Fixed** (reuse same weights each iteration) |
| **What scaling laws measure** | Effective depth (sequential steps) | Effective depth (sequential steps) |

**Conclusion**: Both claims agree that **many sequential computational steps (effective depth) are needed for complex reasoning/computation**. Giannou et al. show you can get those steps by *looping a small fixed-depth block* (parameter-efficient, programmable), while standard scaling gets them by *stacking many unique layers* (parameter-heavy, learned). The "constant-depth" claim refers to the **per-iteration architecture**, not the total computation.
```

## q064 — recorded 3/5, fresh re-judge 3/5 (agrees)

Question: Trace low-bit: LLM.int8() (2022) → GPTQ/AWQ (2023) → FP8 training (2024) → FP4 (2025). When did the field move from quantising *after* training to training *in* low precision, and why?

- [SUPPORTED] LLM.int8() converts a pretrained checkpoint for immediate inference.
- [MISSED] GPTQ uses one-shot second-order weight quantization.
- [SUPPORTED] AWQ targets low-bit weight-only quantization.
- [MISSED] DeepSeek-V3 performs compute-heavy training operations in FP8 mixed precision.
- [SUPPORTED] FP4 All the Way uses predominantly FP4 weights, activations and gradients in training.

Agent answer:

```
Based on the corpus, the transition from **post-training quantization (PTQ)** to **training in low precision (quantization-aware training / fully quantized training)** occurred in **2023–2024**, driven by two converging factors: the **breakdown of PTQ below 8 bits** and the **arrival of hardware support for low-precision training**.

---

### 1. 2022–2023: The PTQ era (quantising *after* training)

| Method | Year | Type | Key claim |
|--------|------|------|-----------|
| **LLM.int8()** [arXiv:2208.07339] | 2022 | PTQ (W8A8) | “A 175B parameter 16/32-bit checkpoint can be loaded, converted to Int8, and used immediately without performance degradation.” |
| **GPTQ** [arXiv:2210.17323] | 2022/2023 (ICLR 2023) | PTQ (weight-only, 3–4 bit) | “A new one-shot weight quantization method… precise enough to compress such models to 3 or 4 bits per parameter without significant loss of accuracy.” |
| **AWQ** [arXiv:2306.00978] | 2023 | PTQ (weight-only, 3–4 bit) | “AWQ does not rely on any backpropagation or reconstruction… preserving the generalist abilities of LLMs.” |

All three are **post-training**: they take a pre-trained FP16/BF16 model and quantise it without gradient-based retraining.

---

### 2. Mid-2023: First recognition that PTQ hits a wall & QAT is needed

**LLM-QAT** [arXiv:2305.17888] (May 2023) explicitly states:

> “Unfortunately, SoTA post-training quantization methods dramatically degrade in quality when pushed beyond 8-bits. For higher quantization levels, we find it necessary to resort to quantization-aware training (QAT). **To our knowledge, QAT for LLMs has not been investigated before.**” (p.2)

They propose **data-free QAT** (distillation from the pre-trained model) to reach 4-bit precision, acknowledging that QAT was previously avoided because “LLM training is technically difficult and resource intensive” and “QAT needs training data, which for LLMs is difficult to obtain.”

---

### 3. Late 2023: Hardware enables *native* low-precision training (FP8)

**FP8 mixed-precision training framework** [arXiv:2310.18313] (Oct 2023) declares:

> “**LLM training and tuning with 8-bit low-precision were not well-explored in previous works, because the hardware support for FP8 is not available before the release of Nvidia Hopper infrastructure.** This work presents the first exploration of FP8 pre-training and fine-tuning for LLMs…” (p.13)

- Hopper (H100) arrived in 2022; the Transformer Engine (2022) initially only supported FP8 for linear-layer compute, keeping weights/gradients/optimizer in FP16/BF16.
- This paper extends FP8 to **weights, gradients, optimizer states, and communication** — i.e., *training in FP8* — achieving 27–37% speedups on 7B–175B models with BF16-matching quality.

---

### 4. 2025: Fully quantised training at 4 bits (FP4)

**FP4 All the Way** [arXiv:2505.19115] (May 2025) demonstrates:

> “We demonstrate, for the first time, **fully quantized training (FQT) of large language models (LLMs) using predominantly 4-bit floating-point (FP4) precision for weights, activations, and gradients** on datasets up to 200 billion tokens.” (Abstract)

They identify a theoretical threshold (gradient noise vs. quantisation noise) and use a brief **quantization-aware fine-tuning (QAF)** phase to close the remaining gap to BF16.

---

### Why the field moved

| Reason | Evidence |
|--------|----------|
| **PTQ quality collapses below 8 bits** | LLM-QAT: “SoTA post-training quantization methods dramatically degrade in quality when pushed beyond 8-bits.” [arXiv:2305.17888 p.2] |
| **Hardware support for low-precision *training* arrived** | FP8 paper: “LLM training and tuning with 8-bit low-precision were not well-explored… because the hardware support for FP8 is not available before the release of Nvidia Hopper infrastructure.” [arXiv:2310.18313 p.13] |
| **End-to-end low-precision training avoids PTQ’s calibration/overfitting issues** | AWQ notes GPTQ “may over-fit the calibration set during reconstruction, distorting the learned features on out-of-distribution domains.” [arXiv:2306.00978 p.1] |
| **Scaling laws demand training-cost reduction** | FP8 paper: “We delve into the utilization of low-precision techniques to mitigate the training costs, which is a crucial step for the continued expansion of language models.” [arXiv:2310.18313 p.13] |
| **Theoretical understanding of gradient-noise limits** | FP4 paper identifies a critical threshold: “when the full-precision gradient standard deviation falls approximately below √3 times the quantization noise, training stagnates.” [arXiv:2505.19115 p.1] |

---

### Summary timeline

| Year | Paradigm | Representative work |
|------|----------|---------------------|
| **2022** | PTQ (8-bit) | LLM.int8() |
| **2022–2023** | PTQ (3–4-bit weight-only) | GPTQ, AWQ |
| **Mid-2023** | First LLM QAT (data-free, 4-bit) | LLM-QAT |
| **Late 2023** | Native FP8 *training* (pre-train + fine-tune) | FP8 mixed-precision framework (Hopper-enabled) |
| **2025** | Fully quantised FP4 *training* (FQT) | FP4 All the Way |

**The pivot point is 2023**: LLM-QAT (May) showed QAT was *necessary* below 8 bits, and the FP8 training paper (Oct) showed it had become *practical* thanks to Hopper hardware. By 2025, the same logic pushed training down to FP4.
```

## q065 — recorded 4/5, fresh re-judge 4/5 (agrees)

Question: Trace looped / recurrent depth: Universal Transformer (2018) → Looped Programmable Computers (2023) → Length Generalization (2024) → Mixture-of-Recursions (2025). What was learned at each step, and what is still unproven?

- [SUPPORTED] Universal Transformer includes dynamic per-position halting.
- [SUPPORTED] Programmable Computers programs weights and loops the transformer.
- [SUPPORTED] Length Generalization reports gains from adaptive iteration.
- [SUPPORTED] Mixture-of-Recursions assigns different depths to individual tokens.
- [MISSED] MoR explicitly calls for larger-scale validation.

Agent answer:

```
Based on my retrieval and verification across all four papers in the corpus, here is what was learned at each step and what remains unproven:

---

### 1. **Universal Transformer (2018, ICLR 2019)** — arXiv:1807.03819

**What was learned:**
- **Recurrent depth over sequence positions**: Instead of a fixed stack of layers, a single shared transition function (self-attention + position-wise FFN) is applied repeatedly over *depth* (revisions of each symbol's representation), enabling variable depth per symbol [p.3].
- **Weight sharing across depth** strikes an effective balance between inductive bias and expressivity, matching or exceeding deep non-shared Transformers on machine translation (UT base 28.9 BLEU vs Transformer base 28.0) and significantly improving on algorithmic tasks, bAbI, and LAMBADA [pp.9–10].
- **Conditional computation via Adaptive Computation Time (ACT)**: A dynamic per-position halting mechanism lets the model choose refinement steps per symbol. This improved accuracy on structured algorithmic/linguistic tasks, though it *marginally degraded* results on machine translation [pp.2, 10].
- **Computational universality (theoretical)**: Given sufficient memory, the UT is Turing-complete — it can simulate any Turing machine, closing the gap between practical sequence models and models like Neural GPU/Neural Turing Machine [p.9].

**What remains unproven / limitations acknowledged:**
- The ACT halting mechanism *degraded* MT performance slightly, so its benefit at scale on natural language is not established [p.10].
- Computational universality is a *theoretical* result requiring "sufficient memory" — not demonstrated empirically at scale [p.9].
- The paper does not prove that the *learned* recurrent dynamics actually implement general algorithms; it shows expressivity, not learnability of arbitrary computations.

---

### 2. **Looped Transformers as Programmable Computers (2023)** — arXiv:2301.13196

**What was learned:**
- A **constant-depth (13-layer) looped Transformer** can be *hand-programmed* (with specific weights) to emulate a **universal computer**: the input sequence acts as a "punchcard" carrying instructions and memory [p.1].
- The authors construct **basic computing primitives** from attention blocks: embedding edit operations, non-linear functions, function calls, program counters, conditional branches [p.8].
- These primitives compose into a **small instruction-set computer** that can execute iterative algorithms: a basic calculator, a linear algebra library, and **in-context learning via backpropagation (SGD)** on general loss functions — *without* the model depth scaling with program length [pp.1, 33, 38].
- This demonstrates the **versatility of the attention mechanism** and that *shallow* looped Transformers can express full-fledged programs [p.1].

**What remains unproven / limitations acknowledged:**
- **This is a construction/expressivity result, not a learning result.** The weights are *programmed by hand*, not learned via gradient descent from data. The paper does not show these programs can be *discovered* by training [pp.1, 5, 38].
- The construction assumes exact weight settings; robustness to noise/approximation is not studied.
- No empirical evaluation on natural language tasks — purely algorithmic/synthetic demonstration.

---

### 3. **Looped Transformers for Length Generalization (2024, ICLR 2025)** — arXiv:2409.15647

**What was learned:**
- **Looped Transformers with adaptive step counts** significantly improve **length generalization** on algorithmic tasks with known iterative solutions (Parity, Copy, Addition, Multiplication, Unique set) [pp.1, 7].
- **n-RASP-L framework**: Tasks solvable by *n* iterations of a length-generalizable RASP-L operation (expressible by a finite Transformer) can be learned *end-to-end* with only **step-dependent supervision on the final answer** — no intermediate CoT/scratchpad supervision required [pp.1, 5].
- At inference, the model can **adapt the number of loops** to the input length, implicitly learning the iterative algorithm and generalizing to *much longer* sequences than seen in training [pp.1, 2].

**What remains unproven / limitations explicitly listed [p.10]:**
- **n-RASP-L does not support tasks requiring multiple sequential loops** (e.g., nested loops) — extending the formalism is future work.
- **Direct looped training is computationally demanding** for many steps; gradient-stopping tricks (like Clark et al. 2023) may trade off performance.
- **Experiments limited to small lengths/steps** due to compute constraints; generalization to *diverse* longer tasks not tested.
- **Requires ground-truth step count in training data** — an extra supervision signal vs. standard end-to-end training.
- **No positional embeddings used (NoPE)**; synergy with learned positional encodings unexplored.
- Results are on *synthetic algorithmic tasks*; transfer to natural language reasoning not established.

---

### 4. **Mixture-of-Recursions (MoR, 2025)** — arXiv:2507.10524

**What was learned:**
- A **unified framework** combining **parameter sharing** (shared recursion block) + **adaptive token-level computation** (lightweight routers) + **efficient KV caching** (recursion-wise caching / recursive KV sharing) [pp.1, 4].
- Two routing paradigms: **expert-choice** (top-*k* tokens continue at each step) and **token-choice** (fixed depth assigned upfront) [p.4].
- At scales **135M–1.7B parameters** (FineWeb-Edu, up to 16.5e18 FLOPs), MoR forms a **new Pareto frontier**: lower validation perplexity, higher few-shot accuracy, and *higher inference throughput* than both vanilla and fixed-depth recursive baselines [pp.1, 6, 12].
- **Recursion-wise KV caching** avoids caching dropped tokens, reducing quadratic attention and memory access costs [p.4].

**What remains unproven / limitations explicitly listed [p.12]:**
- **Reasoning-specific MoR models not explored**: The paper focuses on language modeling perplexity and few-shot accuracy, not explicit reasoning/algorithmic tasks. Redundancy in reasoning chains (addressed by early-exit in other work) is noted as future work [p.12].
- Whether adaptive depth truly captures **"thinking" vs. mere compute allocation** is not proven — the router's decisions are not interpreted.
- **Scaling beyond 1.7B parameters** not demonstrated.
- The **KV sharing variant** trades off some quality for memory; the Pareto-optimal trade-off at larger scales is untested.
- No theoretical guarantees on *what* the learned recursion depths correspond to (unlike the n-RASP-L analysis in the 2024 paper).

---

### Summary of the Trajectory

| Paper | Core Contribution | Learned (Empirical/Theoretical) | Key Unproven Gaps |
|-------|-------------------|----------------------------------|-------------------|
| **Universal Transformer (2018)** | Recurrent depth + weight sharing + ACT halting | Variable-depth Transformers match/exceed fixed-depth on MT & algorithmic tasks; Turing-complete *in principle* | ACT hurts MT; universality requires infinite memory; no proof *learned* dynamics implement general algorithms |
| **Looped Programmable Computers (2023)** | Hand-crafted weights → universal computer in a loop | 13-layer looped TF can *express* calculator, linear algebra, SGD via punchcard input | **Not a learning result** — weights programmed, not trained; no natural language evaluation |
| **Length Generalization (2024)** | Adaptive loops + n-RASP-L + step-dependent supervision | Looped TFs *learn* length-generalizable iterative algorithms on synthetic tasks | No nested loops; needs step-count supervision; small scale; NoPE only; no NL transfer |
| **Mixture-of-Recursions (2025)** | Unified param-sharing + token-wise adaptive depth + KV caching | New Pareto frontier on LM perplexity/few-shot at 135M–1.7B; higher throughput | No reasoning/algorithmic eval; router interpretability unproven; >1.7B untested |

**The central unproven thread across all four**: *Whether adaptive recurrent depth can be **reliably learned** (not just constructed) to perform **general, robust reasoning** on **natural language** at **large scale** — and whether the learned recursion patterns correspond to human-interpretable algorithmic steps.* The 2023 paper shows *expressivity*, the 2024 paper shows *learnability on synthetic algorithmic tasks*, and the 2025 paper shows *efficiency on language modeling* — but the gap between "learns to iterate on Parity" and "learns to reason like a programmer" remains open.
```

## q013 — recorded 1/2, fresh re-judge 1/2 (agrees)

Question: ORPO folds preference alignment into SFT in one step; DPO needs SFT first, then a preference phase. What do you lose by skipping the separate preference phase, and when is that loss acceptable?

- [SUPPORTED] ORPO combines supervised training and preference alignment in one stage.
- [MISSED] DPO’s standard setup starts with an SFT model; this is not a proof of universal necessity.

Agent answer:

```
Based on my review of the ORPO paper (2403.07691) and the DPO paper (2305.18290), here's what you lose by skipping the separate preference phase, and when that loss is acceptable.

## What you lose by skipping the separate preference phase

### 1. **Explicit KL-constraint anchoring to a frozen reference model**
DPO uses a frozen reference model (π_ref = π_SFT) and a KL-divergence constraint controlled by β. As the DPO paper states: "The added constraint is important, as it prevents the model from deviating too far from the distribution on which the reward model is accurate, as well as maintaining the generation diversity and preventing mode-collapse to single high-reward answers" [arXiv:2305.18290 p.4]. ORPO has no frozen reference model and no explicit KL constraint — it directly updates the model during SFT with an odds-ratio penalty term.

### 2. **Dynamic per-example importance weighting**
DPO's gradient weights each example by "how much higher the implicit reward model rates the dispreferred completions, scaled by β, i.e., how incorrectly the implicit reward model orders the completions, accounting for the strength of the KL constraint" [arXiv:2305.18290 p.5]. The DPO paper notes this weighting is critical: "a naïve version of this method without the weighting coefficient can cause the language model to degenerate" [arXiv:2305.18290 p.5]. ORPO uses a fixed λ-weighted odds-ratio penalty without this adaptive weighting.

### 3. **Separate domain-adaptation phase before preference optimization**
In DPO, SFT first "tailors the pre-trained language models to the desired domain by increasing the log probabilities of pertinent tokens" [arXiv:2403.07691 p.3], then the preference phase refines preferences on top of that adapted model. ORPO does both simultaneously. The ORPO paper acknowledges that SFT alone "inadvertently increases the likelihood of generating tokens in undesirable styles" [arXiv:2403.07691 p.3], and argues its odds-ratio penalty suffices to counteract this — but this is an empirical claim, not a theoretical guarantee.

### 4. **Direct optimization of the RLHF objective**
DPO "implicitly optimizes the same objective as existing RLHF algorithms (reward maximization with a KL-divergence constraint)" [arXiv:2305.18290 p.2]. ORPO optimizes a different objective (NLL + log odds-ratio penalty) that the ORPO paper argues is "a sensible choice for contrasting favored and disfavored styles during SFT" [arXiv:2403.07691 p.1], but it is not derived from the RLHF objective.

---

## When the loss is acceptable (per ORPO paper's empirical claims)

The ORPO paper argues the trade-off is favorable in these settings:

| Condition | Evidence from ORPO paper |
|-----------|--------------------------|
| **Computational efficiency is critical** | ORPO requires "half the number of forward passes required for each batch during training" (no reference model) and less memory [arXiv:2403.07691 p.9] |
| **Larger models (7B+)** | Win rate against DPO increases with model size: 41.7% (125M) → 49.4% (350M) → **70.9% (1.3B)** on HH-RLHF [arXiv:2403.07691 p.7, Table 2] |
| **Limited preference data** | "Llama-2 + SFT and Llama-2 + SFT + DPO yielded models with outputs that could not be evaluated" after 3 epochs of DPO, while ORPO "can rapidly learn the desired domain and the preference with limited data" [arXiv:2403.07691 p.6] |
| **Simpler training pipeline desired** | Single-stage, no reference model, no separate SFT checkpoint management |
| **Instruction-following benchmarks** | ORPO models (Mistral-ORPO-α/β) exceed larger DPO/RLHF models on AlpacaEval 1.0/2.0 [arXiv:2403.07691 p.6, Table 1] |

---

## Important caveat

The ORPO paper **does not discuss failure modes or limitations** of its monolithic approach — it presents ORPO as an improvement. The DPO paper provides the theoretical rationale for why the separate phase and reference model exist (KL constraint, diversity preservation, mode-collapse prevention). Whether ORPO's empirical gains on the tested benchmarks generalize to all settings (e.g., safety-critical alignment, very long training runs, out-of-distribution prompts) is not established in the corpus.

**Bottom line**: You lose the explicit KL-constrained optimization framework that theoretically guarantees proximity to the SFT distribution and prevents mode-collapse. This loss appears acceptable when compute is limited, models are larger (≥1.3B), preference data is scarce, or you prioritize a simpler pipeline — but the corpus does not establish safety or robustness guarantees for skipping the separate phase.
```

## q027 — skipped, infra failure (not re-judged)

Error: Recursion limit of 100 reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key.
For troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT
