# Gate 0-v4.1 Mechanical Clarification: Pre-Observation Criteria for `CovGPO` Non-Dominance, `q=1` Separation, 7B Smoke Gate & Incident Log

- **Frozen At (UTC):** 2026-11-29T01:51:00Z
- **Clarifies:** `Gate 0-v4` (commit `e1a17e1f`). Strictly prior to observing any `CovGPO`, `q=1`, `Qwen2.5-7B`, or WebShop `s3–s6` endpoint.

## 1. Exact Mechanical Definition of `CovGPO` Non-Dominance & `r2 > q=1` (ALFWorld `s1–s3`, `n = 3`)

1. **ALFWorld `CovGPO` Non-Dominance (`s1–s3`, `progpo C2, λ=0.3, τ=1e-3`, verified `fp32 max_abs_diff < 1e-6` vs `covgpo-official`):**
   - `CovGPO` is declared **dominant** (triggering Outcome C / HOLD) if **either**:
     - `mean_3seed(CovGPO − r2)` on primary **step-150 Unseen 134** exceeds **`+1.0 pp`** (or `CovGPO` beats `r2` on `3/3` seeds on Unseen 134), **OR**
     - `mean_3seed(CovGPO − r2)` on **step-150 Unseen 134** is within `[−1.0 pp, +1.0 pp]` **AND** `mean_3seed(CovGPO − r2)` on secondary early **`AUC(5–60)`** exceeds **`+2.0 pp`** (meaning `CovGPO` matches/beats `r2` both at endpoint AND in early sample efficiency).
   - Otherwise `CovGPO` is **non-dominant** (allowing Outcome A or B if all other gates pass; if `r2 − CovGPO` is within `(−1.0 pp, +1.5 pp)` on Unseen 134 while `r2` leads `AUC(5–60)` by `≥ +3.0 pp`, the paper explicitly frames the comparison against `CovGPO` as **matched endpoint + faster early learning / donor-learned structure**, never claiming an unsupported endpoint superiority margin).
2. **ALFWorld `r2 > q=1` Placebo Separation (`s1–s3`, `control='permute', control_fraction=1.0, control_seed=7`):**
   - `r2` passes placebo separation if `mean_3seed(r2 − q=1) ≥ +1.5 pp` on step-150 Unseen 134 (with at least `2/3` seeds positive) **OR** `mean_3seed(r2 − q=1) ≥ +4.0 pp` on early `AUC(5–60)` (with `3/3` seeds positive) and `mean_3seed(r2 − q=1) ≥ +0.5 pp` on step-150 Unseen 134.
3. **WebShop `CovGPO` Non-Dominance (`s3–s6`, `n = 4`, sealed 512-family test set):**
   - For Outcome A, `mean_4seed(v3.3 − CovGPO)` on sealed 512-family success rate must be `≥ −0.5 pp` (i.e., `CovGPO` does not exceed `v3.3` by `> 0.5 pp`).

## 2. Frozen `Qwen2.5-7B-Instruct` 5-Iter `4×H100` Smoke Pass Criteria (Locked Pre-Observation)

- **Hardware & Frozen Recipe:** `4×H100 94GB`, `TP=2`, `FSDP=4`, `param_offload=False`, `optimizer_offload=False`, `enable_gradient_checkpointing=True`, `gpu_memory_utilization=0.45`, `ppo_micro_batch_size_per_gpu=8`, `log_prob_micro_batch_size_per_gpu=16` (global batch & mini-batch 256 identical to 1.5B; all GRADUS hyperparams unchanged; `world_size` driver-batch invariance verified `< 1e-6`).
- **Mechanical Pass Criteria:**
  1. All 5 training iterations finish without OOM; losses strictly finite; `v83/scale > 0` on every iteration with AF groups; peak per-GPU memory `≤ 85 GB`.
  2. Projected full-run cost `T_7b = (mean_s_per_iter × 150 × 4 × 1.15) / 3600 + val_overhead ≤ 205.5 H100h` (fitting inside `454 + 16 × 14 + 4 × T_7b ≤ 1,500 H100h`, and `≤ 191.5 H100h` if calendar-gated WebShop `B1-①` is ever added) AND projected completion `≤ 2027-01-03`.
  3. Diagnostic check only (never changing prompt/recipe): log `valid_action_ratio` over steps 1–5 given 7B base `42.7%` vs 1.5B `86.5%`.
- **Confirmation Seeds (`n = 2` pairs = 4 runs):** `s1, s2` (`r2` vs `GiGPO [beta=0]`), submitted jointly once all 10 ALFWorld 1.5B core runs are completed or running past step-5 validation.

## 3. Incident & Scope Log (Zero Result Dependence)

1. **`alf-gg-s3-h100` (`29790793`, `gcn160`):** Aborted at `step -1` (`00:45:04`) due to transient Ray/NCCL `Fatal Python error: Aborted` prior to any training or validation observation. Cleaned and resubmitted identically with `--exclude=gcn160` (`29806624`).
2. **`eval-alf-s1-r2` (`29791004`):** Timed out at `3:00:00` after finishing Full Unseen 134 (`123/134`), Full Seen 140 (`125/140`), and `5×512` seeds `123/456`, before flushing `summary.json`. Resubmitted as a clean 5h `--only r2` + `--only pair` job (`29806625`); re-computed Unseen 134 / Seen 140 will be verified bit-exact against `29791004` (any discrepancy reported transparently without cherry-picking).
3. **WebShop Scope Discipline:** Despite `T_ws ≈ 14 H100h/run`, `s7–s8` remain **excluded** (no post-hoc sample expansion after viewing `s3` early val), and `s0` H100 bridge is omitted (all confirmation inference uses pure H100 `s3–s6`; `B4-3` may optionally be replayed on `s3 v3.3` step-150 at 0 SBU on `3800` using strictly non-sealed training tasks). Calendar-gated `B1-①` (`56 H100h`) remains strictly conditional on: (i) 7B passing `S-Budget` with `T_7b ≤ 191.5h`, and (ii) all 30 core runs running or completed prior to `2026-12-20`.
