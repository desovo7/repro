# Gate 0-W: WebShop ICML 2027 Confirmation & Mechanism Attribution Prespecification (Frozen Before Confirmation Training)

- **Frozen At (UTC):** 2026-11-27T18:30:42Z
- **Scope:** WebShop Qwen2.5-1.5B-Instruct confirmation panel (`M3-B+`: `s3–s8`), mechanism attribution (`B1`: `s3–s6`), CovGPO same-stack baseline (`B3`: `s3–s6`), and B4 mechanistic verification.
- **Discovery vs. Confirmation Separation:**
  - **Discovery / Exploratory Set (Excluded from Confirmation Inference):** `s0` (dev tuning seed, H800), `s1, s2` (exploratory untuned H800 seeds used to discover 3-way transition decomposition, monotonic training diagnostics, and B4-1 log-ratio reversal). Pooled `s0–s8` summaries are strictly labeled *exploratory/descriptive with hardware fixed effect*.
  - **Confirmation Set (Strict Single-Hardware Pairing on Snellius `gpu_h100`):**
    - Primary Main Table (`M3-B+`): **6 new paired seeds `s3, s4, s5, s6, s7, s8`** (`env.seed ∈ {3..8}`, 12 runs: `GRADUS v3.3` vs `GiGPO mean_norm [gradus_webshop.enabled=false]`).
    - Mechanism Attribution (`B1`): **4 confirmation seeds `s3–s6`** (reusing `M3-B+` full & GiGPO):
      - Core Mandatory (8 runs): **Arm ①** (actual `episode_credit` only, stepwise disabled) & **Arm ③** (donor-free minimal Buy/Timeout episode prior).
      - Wave 2 K2-Verified Placebo (4 runs): **Arm ④** (`control='rank_shuffle'`, preserving support set, coverage mask, energy, and `episode_credit` channel; fixed RNG).
    - Same-Stack Strong Neighbor (`B3`): **4 confirmation seeds `s3–s6`** running **CovGPO** (`arXiv:2607.22724`, official `progpo_enable=true, lambda_aux=0.3, std_threshold=1e-3, progress_mode=C2`, verified bit-exact on mixed groups and exact to 6 decimals on all-fail clusters in 0-GPU frozen-batch equivalence check), adapted to our 15-step 10/0 reward budget (explicitly labeled as adapted same-budget comparison, not claiming superiority on CovGPO's 30-step score-reward protocol).

## 1. Frozen Software, Data, and Bidirectional Sealed Test Set Contracts

- **Frozen Code:** `desovo7/repro` branch `gradus-webshop-v33-20261124` (commit `115e8c9f`, `experiments/webshop_v33`, 146/146 unit tests PASS) + `vendor/verl_agent` commit `20bd331` (11/11 SHA256 verified).
- **Frozen Snellius Environment (`~/projects/hanning/gradus/.venv`):** `pip freeze` SHA256 = `9639c1f7967109788ca88467d2e325dc637a9b637de02e42f680cebe59d1d9fe`.
- **Frozen Model Contract (`Qwen2.5-1.5B-Instruct`):** `9fefc50983db24a88c330d545b7393696577e3c2c21b8f828e9bbb5435794524`.
- **Hard JVM Cap Assertion:** Every WebShop Slurm script and Ray worker enforces `JAVA_TOOL_OPTIONS="-Xmx128m -Xms16m -XX:+UseSerialGC"` (refusing startup if absent).
- **Bidirectionally Excluded Sealed Confirmation Test Set (`B6`):**
  - Manifest: `webshop_sealed_512_manifest.json`, SHA256 = `be17f5e6d2f65f05af63de92fb5f353e4970eb30c5466265c865ac76cd77c632`.
  - Deduplication Key: `(ASIN, price-normalized instruction text, attributes, options)` family.
  - Composition: **512 unique unseen goal families** across **245 ASINs**, including **all 65 strictly unseen-ASIN families** (58 unseen ASINs), with verified **0 overlap** against `dev-512 ∪ s0–s2 train`.
  - **Bidirectional Training Sampler Exclusion:** Every future confirmation run (`s3–s8`, `B1`, `B3`) excludes all 512 sealed normalized instructions at `WebshopWorker` initialization (leaving 6,389 families for training) and logs all sampled training instructions to `gradus/train_traces.jsonl` for automated post-hoc `intersection == 0` assertion before table generation.
  - **Additional Reference Splits:** Dev-512 panel (for direct continuity with `s0–s2`) and standard WebShop `seed(233)` split (secondary reference). **Primary confirmation test set is the sealed 512-family set** (evaluated once at Gate 2a→2b, strictly at fixed **step 150**; steps 140/145 reported solely in Appendix).
  - **Single-Hardware Evaluation Rule:** ALL WebShop checkpoints (including re-evaluation of H800 `s0–s2` checkpoints alongside H100 `s3–s8`, `B1`, `B3`) are evaluated on **Snellius `gpu_h100`** under the single frozen `.venv`.

## 2. Discovery Findings Frozen as Confirmable Hypotheses (From `s0–s2` P0.1/P0.2/B4-1)

- **P0.1A Discovery (H800 `s0–s2`, N=4,608 eps):** 99.6% of pooled task-score gain (`+0.01708 / +0.01715`) comes from net `WrongBuy -> Success` conversion (+86 tasks, +1.87 pp) plus `WrongBuy -> WrongBuy` partial score (`+0.00218`); Timeout net contribution is `−0.00211` (+0.46 pp timeouts). Original "credit reduces timeouts" claim is **permanently retracted**.
- **P0.1B Discovery (Monotonic `s0 > s1 > s2`):** `rank_coverage_fraction` (`0.542 / 0.540 / 0.498`), late all-failed timeout rate (`0.128 / 0.226 / 0.288`), and late format error rate (`0.0030 / 0.0019 / 0.0043`).
- **P0.2B K2 Perturbation Verification (`s0` 150-iter frozen replay, N=42,465 AF nonzero actions):** `rank_shuffle` alters 150/150 iters (2,027 labels), changes **65.87%** of AF nonzero actions, flips **7.83%** of signs, with relative L2 = **0.537**. **Minimum valid K2 threshold for B1-④ runs:** ≥30% changed AF actions AND ≥3% sign flips on rank-eligible groups (below threshold → report intervention vacuous).
- **M4-A Offline Audit (`s0` 150 iters):** Stripped weak features `(page_before, page_after, changed, is_buy, fmt_ok)` explain only `R^2 = 0.3029` (`r = 0.5503`) of full v3.3 centered credit.
- **B4-1 Discovery (`s0–s2` GPU 2):** Checkpoint log-ratio `Delta_L = L_v33 - L_GiGPO` on frozen product pages tracks timeout shift with exact rank correlation `ρ = −1.00` (`s0: +0.86 → TO −2.86pp`; `s2: −2.27 → TO +1.17pp`; `s1: −3.14 → TO +3.06pp`).

## 3. Pre-Registered H100↔H800 Bridge & Statistical Decision Rules

- **H100↔H800 `s0` Eval Bridge Threshold (Pre-Registered BEFORE Viewing Bridge Output):** Re-evaluating H800 `s0` `v3.3` & `GiGPO` step-150 checkpoints on Snellius H100 on the 512×3 panel must yield each arm within `±2.5 pp` of H800 (`74.67% / 70.64%`) and paired difference within `±2.5 pp` of `+4.04 pp`. Outside threshold → investigate vLLM/decoding discrepancy before proceeding.
- **Primary Hypothesis (Family-wise α = 0.05, Single Primary Endpoint):**
  - **H_main:** Across confirmation seeds `s3–s8` (`n = 6`), seed-level paired success-rate difference `Delta_succ = GRADUS_v33 − GiGPO` on the sealed 512-family test set at step 150 is positive (primary test: seed-level paired t-test & nested mixed-effects model; conditional task-clustered 95% CI reported alongside).
- **Secondary Hypotheses (Holm-Bonferroni Adjusted across B1/B3/Score/Mechanism):**
  - **H_score:** Paired task-score difference `Delta_score > 0` on `s3–s8`.
  - **H_mech_ep (B1-①):** `v3.3 full − B1_episode_only > +1.5 pp` (MDE) on `s3–s6` (`n=4`); difference within `[−1.5, +1.5] pp` → **unidentified** (never declared equivalent!).
  - **H_mech_prior (B1-③):** `v3.3 full − B1_minimal_prior > +1.5 pp` on `s3–s6`.
  - **H_mech_rank (B1-④):** `v3.3 full − B1_rank_shuffle > +1.5 pp` on `s3–s6` (conditional on K2 perturbation threshold passing).
  - **H_covgpo (B3):** Paired comparison `v3.3 − CovGPO` on `s3–s6` (non-inferiority margin `−1.5 pp`; superiority margin `+1.5 pp`; otherwise `unidentified`).
  - **H_decomp:** Primary score contribution on `s3–s8` comes from net `WrongBuy -> Success` transition (3-way exhaustive environment terminal label `{S, WB, T}`, `format_error` orthogonal flag).
- **Pre-Committed Gate 2b Three-Way Narrative Selection (Locked Before Unblinding):**
  - **Outcome A (Method + Mechanism Paper):** `H_main` positive (mean `≥ +2.0 pp` on `s3–s8`, seed-level positive trend) AND at least one of `H_mech_ep / H_mech_prior / H_mech_rank` shows positive discriminating evidence AND CovGPO does not dominate → Title framing: *Learned Progress Credit in All-Failed Groups Improves Multi-Turn Agentic RL*.
  - **Outcome B (Diagnostic / Boundary Paper):** A competing explanation receives **positive discriminating evidence** (e.g., `B1-①` or `B1-③` matches/exceeds full with high precision while `v3.5`/Toy-Shop/B4 confirm gradient-inversion boundary, OR ALFWorld learned rank succeeds while WebShop is terminal-prior driven) → Title framing: *When All-Failed Credit Helps or Inverts: Diagnosing Progress vs. Terminal Signals in Agentic RL*.
  - **Outcome C (Underpowered / Inconclusive → HOLD):** Main effect falls in unidentified band AND B1 arms cannot separate competing explanations → **Do NOT submit to ICML 2027** and **never repackage Outcome C as Outcome B via Toy-Shop consistency**.
- **7B Scale (`M5-A`):** Default **No-Go**. Only unlocked at 2026-12-10 early gate if base-7B 0-training AF ≥ 10% AND full 10-iter 7B H100 smoke proves conservative ETA ≤ 2026-12-31 within remaining budget without displacing any 1.5B slot.
