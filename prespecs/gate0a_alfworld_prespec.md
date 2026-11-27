# Gate 0-A: ALFWorld ICML 2027 Confirmation Prespecification (Frozen Before Confirmation Training)

- **Frozen At (UTC):** 2026-11-27T18:02:54Z
- **Scope:** ALFWorld Qwen2.5-1.5B-Instruct same-stack confirmation panel (`B2`), frozen strictly prior to launching confirmation seed `s1` (`env.seed=1`).
- **Discovery vs. Confirmation Separation:**
  - **Discovery / Development Seed (Excluded from Confirmation Inference):** `s0` (`gradus-qwen25-h800-s0-r2`, H800). May be replicated same-stack purely as a descriptive bridge, never pooled into confirmation hypothesis tests.
  - **Confirmation Seeds:** `s1, s2, s3` (`env.seed ∈ {1, 2, 3}`), paired within identical hardware, code release, vendor checkout, model contract, and training data.
  - **What `env.seed` Varies:** Explicitly disclosed as task-order / environment RNG seed (not claiming exhaustive sweep of all PyTorch/vLLM init noise); common-random-numbers (CRN) equivalence across paired arms is verified on Iteration 1 task IDs.

## 1. Frozen Software, Data, and Config Contracts (a800-wlx Seed `s1`)

- **Frozen Release:** `gradus-20261106a` (46/46 files SHA256-verified against `gradus/h200_7b/templates/alfworld_r2_release.sha256`, 29/29 unit tests PASS).
- **Frozen Vendor (`verl-agent` commit `20bd331`):** 11/11 critical files SHA256-verified (`VENDOR_MATCH: 11/11`).
- **Frozen Python Environment (`a800-wlx` `/data_b/hhchang/wlx/repro/.venv`):** `pip freeze` SHA256 = `4809dacc3813de1bda163deb8d4b16615439f812157afea9a801311605ba7252` (no package upgrades permitted mid-campaign).
- **Frozen Model Contract (`Qwen2.5-1.5B-Instruct`):** `bb8cc6766e2b87d8efe73fb19f38945b3fe87fc9c03fd92e65eba94d035c6eb8`.
- **Frozen Parquet Data:**
  - `train.parquet` SHA256: `99b1be4662cf37e14e78a9d330279048e730e5efdfd46b6409196264eba0f441`
  - `test.parquet` SHA256: `bd0a0d4fea28cc90ffa0716951b3cf7640a449569c81175757f742dea5b505f2`
- **Zero-Diff Verification (Executed Pre-Launch):**
  - `RuntimeV83.inject` with `repro_v83.credit.beta = 0.0` verified **bit-for-bit identical** to untouched native `advantages` (`scale == 0.0`, `nonzero_delta_tokens == 0`).
  - Config whitelist diff between GRADUS `r2` and paired `GiGPO` verified: differs ONLY in `{experiment_name, default_local_dir, _temp_dir, run_id, output_dir, credit.beta, config_hash}`.
- **Frozen `s1` Arm Configs (`a800-wlx`, 2×A800 NV8 pairs):**
  - **GRADUS `r2` (`beta=0.5`, GPUs `0,3`):** `alfworld-gradus-r2-a800-s1-20261128`
    - `config_sha256`: `66a6b9921931fb61c3e19df8bff8f39e301cbfc62e72cb59edb5f06ea2f9577a`
    - `repro_config_hash`: `3d8b8218c8bb6c99fbfb84486a738334639710f5015e5faeaa2edcf25be6750b`
  - **Paired `GiGPO` (`beta=0.0`, GPUs `1,2`):** `alfworld-gigpo-a800-s1-20261128`
    - `config_sha256`: `03a475d56692af737ca91e212e81a471d0d56c82ccc38ead69bc40e251b02e99`
    - `repro_config_hash`: `cbf3c6137c49dfff10bcef9955d94650aa2f6f57fdd5ae3edbcbbcc3ad090e9e`

## 2. Primary & Secondary Endpoints, Pairing, and Hardware Block Rules

- **Primary Checkpoint:** Fixed **step 150** (last iteration; no validation-based checkpoint selection). Step 140/145 reported solely as Appendix sensitivity.
- **Primary Evaluation Protocol (Single Evaluation Machine & Frozen `.venv` for All ALFWorld Checkpoints):**
  - **Primary Metric:** Unseen task-paired success rate across all **134 unique Unseen games** (evaluated with 5×512 CovGPO-comparable replicates + full 134 Unseen / 140 Seen catalog; primary inference preserves the 134 unique game denominator alongside 5×512 summary).
  - **Secondary Metrics (Pre-Registered):**
    1. Early learning speed: built-in validation success AUC over iterations 5–60.
    2. Seen 140-game success rate at step 150.
    3. Training dose-response & mechanism diagnostics (all-failed group fraction, non-zero credit token share, rank coverage).
- **Strict Hardware-as-Block-Factor Rule:**
  - Atomic pairing & migration unit is **`seed × all arms`**. Never split paired arms of the same seed across different GPUs/clusters.
  - Seed `s1` runs paired on `a800-wlx` (symmetric pause/resume: if paused for daytime lab sharing, both arms pause at the identical `save_freq=5` checkpoint step and resume together).
  - **Objective Placement Rule for `s2, s3` (and `C3=0` / rank-permutation ablations on `s1–s2`):** Read dual-run `timing_s/step` over iterations 3–5 of `s1` on `a800-wlx`. If dual-run `s/it > 1100` (or nightly A800 wall-clock capacity cannot finish `s2, s3` by 2026-12-13), place complete seed blocks `s2, s3` (and ablations paired with their host seed) on Snellius `gpu_h100`, explicitly modeling training hardware as a block factor while evaluating ALL ALFWorld checkpoints on ONE single hardware & `.venv`.

## 3. Pre-Committed Outcomes & Falsification / Unidentified Criteria

- **Minimum Meaningful Effect (MDE) & Unidentified Band:**
  - Across `n = 3` confirmation seeds (`s1–s3`), report per-seed paired differences (with task-clustered 95% CI conditional on checkpoint), seed-level mean ± SD, and seed-level paired t-interval.
  - **Positive Confirmation Support:** Paired mean `r2 − GiGPO ≥ +2.0 pp` on 134-Unseen (and 5×512) with 3/3 seeds positive (or 2/3 positive with mean ≥ +3.0 pp and no collapse > −1.0 pp).
  - **Null / Unidentified Band:** Paired mean within `(−1.5 pp, +2.0 pp)` or discordant signs without task-clustered support → explicitly reported as **unidentified / inconclusive**, NEVER claimed as "significant improvement" or "equivalence".
  - **Negative / Reversal:** Paired mean `≤ −1.5 pp` → explicitly report failure to replicate H800 `s0` gain under same-stack confirmation.
- **Ablations (`s1, s2`, same hardware as their paired `r2`/`GiGPO`):** `C3=0` and landmark-rank permutation (logging % actions with changed credit & sign flip rate; rank-permutation results interpreted only if perturbation exceeds prespecified minimum action-change threshold).
- **Failure / Rerun Policy:** If Iteration 1 CRN task-ID verification fails between `r2` and `GiGPO`, abort both arms immediately, fix RNG/seed coupling, record incident, and restart cleanly from step 0. Hardware crash/OOM resumes cleanly via `resume_mode: auto` from the latest verified `V83_COMPLETE.json` checkpoint.

## 4. Pre-Launch Hardware Consolidation Addendum (Frozen Prior to Snellius `sbatch`, 2026-11-27T18:10:01Z)

- **Update:** Prior to launching any confirmation seed, all ALFWorld confirmation seeds (`s1, s2, s3`) and ablations are consolidated onto **Snellius `gpu_h100`** (eliminating cross-hardware block variation within ALFWorld completely). All ALFWorld evaluations will likewise execute on Snellius `gpu_h100` under the same frozen `.venv`.
- **Snellius Frozen `.venv` (`~/projects/hanning/gradus/.venv`) `pip freeze` SHA256:** `9639c1f7967109788ca88467d2e325dc637a9b637de02e42f680cebe59d1d9fe`
- **Snellius Model Contract (`Qwen2.5-1.5B-Instruct`):** `9fefc50983db24a88c330d545b7393696577e3c2c21b8f828e9bbb5435794524`
- **Snellius Zero-Diff & Whitelist Diff:** `SNELLIUS_ZERO_DIFF_AND_WHITELIST: PASS`
- **Frozen Snellius `s1` Arm Configs (2×H100 94GB per arm, `--gpus-per-node=2 --cpus-per-task=32 --mem=320G`):**
  - **GRADUS `r2` (`beta=0.5`):** `alfworld-gradus-r2-h100-s1-20261128`
    - `config_sha256`: `550f96a15feb6c817cc5b7fef5ed2f36149e1a2b54020efc726e5f26f0f63cf1`
    - `repro_config_hash`: `d3c8346b07b54233a49746c4d9d704449deb7138852d74f4d4afa61c75c02e06`
  - **Paired `GiGPO` (`beta=0.0`):** `alfworld-gigpo-h100-s1-20261128`
    - `config_sha256`: `13e3a4046064288160c0b4d362b7ff06d118b84da4f3f8a59da46c6a0e4f2835`
    - `repro_config_hash`: `4a2a3ddb890d84be19dc01ee2ef10852f90d5d7b6e68660521edb2897a79a1d1`
