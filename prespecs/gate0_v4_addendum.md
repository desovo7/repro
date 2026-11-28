# Gate 0-v4 Addendum: Post-`ALFWorld s1` Strategic Reallocation & Second-Scale Gate (Frozen Strictly Prior to `ALFWorld s1` Unseen Evaluation)

- **Frozen At (UTC):** 2026-11-28T15:20:00Z
- **Amends:** `Gate 0-A` (commit `e9961a8d`) and `Gate 0-W` (commit `85bd15f0`).
- **Transparent Pre-Amendment Observation Disclosure:**
  - Prior to drafting this addendum, the authors observed the completed 150-iteration built-in validation curves (128 games every 5 iterations) of Snellius H100 `ALFWorld s1` (`29753946` `r2` vs `29753947` `GiGPO [beta=0]`): `30/30` validation points positive (`step 5–60: 44.40% vs 27.14% [+17.26 pp]`; `step 100–150: 88.99% vs 82.55% [+6.45 pp]`; `step 140/145/150: 94.5/92.2/87.5% vs 86.7/88.3/80.5%`; wall-clock `15h 38m` vs `13h 45m`, `~29.4 H100 GPU-hrs/run`).
  - **Unobserved Primary Endpoint:** Neither `step 150` **Unseen 134**, **Seen 140**, nor **5×512 Unseen** evaluation has been submitted, executed, or observed for `ALFWorld s1` as of this commit timestamp. All WebShop confirmation runs (`s3–s6`) remain unstarted and the sealed 512-family test set remains strictly unblinded.

---

## 1. ALFWorld Confirmation Amendments (`Gate 0-A v4`)

1. **Primary & Secondary Endpoints (Unchanged):**
   - Primary endpoint remains strictly fixed **step-150 Unseen 134** (with **5×512 Unseen** and **Seen 140** reported alongside) across confirmation seeds **`s1, s2, s3`** (`n = 3`), all trained and evaluated on **Snellius `gpu_h100`** under immutable `.venv` SHA `9639c1f7967109788ca88467d2e325dc637a9b637de02e42f680cebe59d1d9fe`.
   - Early learning speed (`AUC(5–60)`) remains a pre-registered **secondary** endpoint, strictly framed as **sample/iteration efficiency** (never wall-clock speedup, as `r2` runs ~14% slower per step than `GiGPO`).
2. **Ablation & Baseline Upgrades (Replacing Low-Power `C3=0` & Generic Rank-Perm):**
   - **Dropped:** `C3=0` (`s1–s2`, 2 runs). Offline audit (`results_ledger.md` X4) shows `C2+C3` vs `C2` credit cosine `0.996–0.997` (`+0.003–0.005` alignment), indicating an overly weak intervention unidentifiable at training scale; reported solely as offline similarity in the Appendix (not claiming C3 useless).
   - **Replaced:** Original generic `s1–s2` landmark-rank permutation is replaced by the dose-calibrated, energy-matched **`q=1` anchor-bucket cyclic permutation placebo across all `s1–s3`** (3 runs, ~87 H100h; calibrated cosine `−0.023`, RMS ratio `1.002`).
   - **Added:** **ALFWorld Same-Stack `CovGPO` (`s1–s3`, 3 runs, ~87 H100h)**, strictly gated by a 0-GPU frozen-batch equivalence verification against `covgpo-official` (`arXiv:2607.22724`, `progpo C2, λ=0.3`).
3. **Unconditional 1.5B Execution:** Regardless of `ALFWorld s1` step-150 Unseen 134 outcome, all 10 remaining ALFWorld 1.5B confirmation runs (`s2–s3` main [4] + `CovGPO s1–s3` [3] + `q=1 s1–s3` [3]) will be executed and reported in full.

---

## 2. WebShop Reallocation Amendments (`Gate 0-W v4` — Focused 16-Run Boundary & Confirmation Matrix)

1. **Focused Confirmation Matrix (`16 runs`, replacing 24–28 runs):**
   - **Main Confirmation (`M3-B+`):** `s3, s4, s5, s6` (`n = 4` pairs = 8 runs: `v3.3` vs `GiGPO mean_norm`).
   - **Strong Concurrent Baseline (`B3`):** `CovGPO` on `s3–s6` (4 runs, explicitly labeled 15-step 10/0 same-budget adaptation).
   - **Sharpest Mechanism Control (`B1-③`):** Donor-free minimal Buy/Timeout episode prior on `s3–s6` (4 runs).
   - **Removed from Mandatory Core:** `s7–s8` (4 runs), `B1-①` (4 runs), and `B1-④` (4 runs). (`B1-①` may only be added as a purely calendar-gated bonus if S1 smoke measures `T_ws ≤ 35 H100h/run`, 2nd-scale runs clear budget, and all 30 core runs finish/run before `2026-12-20`.)
2. **Isolated Python Environment (`.venv-webshop`):**
   - Clone Snellius `.venv` into an independent `.venv-webshop` before `pip install --no-deps selenium` (and any other missing lightweight WebShop dependency without touching `torch/vllm/ray/numpy`), recording the frozen `.venv-webshop` SHA256 prior to S1 smoke while leaving ALFWorld's `.venv` SHA **100% immutable**.
3. **Updated Pre-Committed Outcome A / B / C Decision Rules:**
   - **Outcome A (Dual-Domain Method + Mechanism):** ALFWorld 1.5B `s1–s3` passes Gate 0-A AND `r2 > q=1` AND CovGPO non-dominant **AND** WebShop `s3–s6` (`n = 4`) on sealed 512-family test set achieves mean `Delta_succ ≥ +2.0 pp` (positive seed-level trend) with `v3.3 − B1-③ > +1.5 pp` and CovGPO non-dominant.
   - **Outcome B (Lead-Domain Method + Cross-Domain Mechanism/Boundary):** ALFWorld 1.5B `s1–s3` passes Gate 0-A AND `r2 > q=1` AND CovGPO non-dominant **AND** WebShop provides positive discriminating boundary evidence (e.g., `B1-③` matches/approaches `v3.3` while `v3.5`, `2×2` cross-rule, Toy-Shop DP, and `fp32 B4-2` / `B4-3` document the voluntary-termination gradient-inversion boundary).
   - **Outcome C (HOLD):** Neither Outcome A nor Outcome B is supported → do NOT submit to ICML 2027; never repackage Outcome C as Outcome B.
4. **Pure-Calendar Cutoff (Zero Result-Dependent Stopping):** Hard cutoff `2027-01-03` for all Snellius training; any unstarted/incomplete block is truncated strictly by calendar and disclosed transparently. Sealed 512-family test set is unblinded exactly **once** (`2027-01-04–06`).

---

## 3. Re-Opened Second Model Scale Gate (ALFWorld Same-Family `Qwen2.5-7B` Primary / `Qwen2.5-3B` Fallback)

1. **Candidate Models (`n = 2` new paired seeds, 4 runs, same frozen `r2` vs `GiGPO [beta=0]`):**
   - Primary: `Qwen2.5-7B-Instruct` (must pass actual Snellius 4×H100 sharding 5–10 iter smoke; `gradus/h200_7b/` hardcoded 2×H200).
   - Fallback: `Qwen2.5-3B-Instruct` (2×H100, same Qwen2.5 family). `Qwen3-8B` excluded from training to avoid family + thinking-mode confounding.
2. **Pre-Committed Mechanical Gates (All Must Pass):**
   - **Gate S-Base (`3800` 0-Training Dev Probe, ≤2h, 0 SBU):** On fixed ALFWorld dev games (8 rollouts/game), candidate model must exhibit **all-failed group rate ≥ 15% (ideal ≥ 20%)**, nonzero donor successes, and **base success rate ≤ 70%** (preventing ceiling saturation).
   - **Gate S-Unseen (`ALFWorld s1` Step-150 Unseen 134):** If `s1` net wins **`≥ +1` game (`≥ +0.75 pp`)**, proceed with 2nd-scale cost gate (`+1..+5` net wins adjusts headline emphasis only, never downgrading 7B→3B on 1-seed ±3.7 pp noise); if **`≤ 0` net wins**, **cancel 2nd scale** and run 1.5B core unconditionally.
   - **Gate S-Budget (Hard New-Budget Cap `≤ 1,500 H100h` & ETA `≤ 2027-01-03`):**
     - Dynamic formula: `454 + 16 × T_ws + 4 × T_scale ≤ 1,500 H100h`, where `T_ws` is measured by WebShop S1 10-iter smoke and `T_scale` is measured by 2nd-scale 5–10 iter H100 smoke.
     - Automatic mechanical cascade: if `Qwen2.5-7B` fits (`4 × T_7b ≤ 1,500 − 454 − 16 × T_ws`), run `7B`; else test `Qwen2.5-3B`; else cancel 2nd scale.
3. **Pre-Registered Second-Scale Claim & Queue Priority:**
   - **Claim:** Pre-registered strictly for **early 60-iter sample efficiency (`AUC 5–60`)** and **directional consistency / effect sizes on step-150 Unseen 134 & 5×512** (no formal `n=2` p-values, no mandatory `+2 pp` ceiling gap).
   - **Queue Priority:** Execute 2nd-scale smoke in Wave 0; queue and stabilize all **10 `ALFWorld 1.5B` core runs** BEFORE interleaving 2nd-scale Pairs 1–2 with WebShop blocks.

---

## 4. Narrative Framing Discipline & 0-SBU `3800` Diagnostics

- **Unified Framing (0 GPU):** Present `r2` and `v3.3` as one shared credit core (`gradus_core`) controlled by one MDP structural property (`voluntary_termination`), motivated by the Toy-Shop DP gradient-inversion proposition and empirical `2×2` cross-evidence (explicitly disclosing observation across two domains and never claiming unique theorem derivation).
- **`3800` Dual-GPU Zero-SBU Package:** (i) 0-training ALFWorld `Qwen2.5-7B` & `3B` base AF probes; (ii) full `fp32` `B4-2` single-step update (`24 batches × 2 arms × 2 replicates`); (iii) `B4-3` forced-branching $\hat{Q}^\pi$ (`40–60 pages × 2 actions × 32 CRN rollouts`); (iv) 150-sample double-blind `ready` false-positive audit (CPU).
