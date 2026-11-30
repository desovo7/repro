# Gate 0-v5 Addendum: Post-Wave-1 Consolidation onto Pure Snellius H100 Core + Same-Host H800 Mechanism Suite (`v9`) & ICML 2027 Master Protocol

- **Frozen At (UTC):** 2026-11-30T16:53:00Z
- **Amends:** `Gate 0-A` (`0c581d0`, `e9961a8`), `Gate 0-W` (`85bd15f`), `Gate 0-v4` (`e1a17e1`), and `Gate 0-v4.1` (`208274c`).
- **Scope Note:** This addendum is a **post-observation resource & scope consolidation** filed after observing partial training validation curves and a single seed (`s1`) ALFWorld external evaluation. Every observed result as of this timestamp is disclosed below; prospective pre-commitments in this addendum apply strictly to the explicitly listed **unobserved** runs and endpoints.

---

## 1. Transparent Pre-Amendment Observation Disclosure (Snapshot: `2026-11-30T16:45Z`)

### 1.1 Observed / Completed Prior to This Commit
1. **ALFWorld 1.5B Core (`Snellius gpu_h100`, `s1–s3`, 9/9 Completed & Archived):**
   - Built-in 128-game training-side `val/success_rate` 3-seed means:
     - `GRADUS r2`: `AUC(5–60) = 44.45%`, `Late(100–150) = 91.24%`, `step150 = 91.43%`, `peak = 95.83%` (`3/3` seeds above both baselines).
     - `CovGPO` (same-stack `progpo C2, λ=0.3`): `AUC(5–60) = 38.71%`, `Late = 85.70%`, `step150 = 88.80%`.
     - `GiGPO` (`method=gradus, beta=0.0`): `AUC(5–60) = 24.17%`, `Late = 83.98%`, `step150 = 86.73%`.
   - External evaluation observed **only** for `s1` (`r2` vs `GiGPO`): Unseen 134 `125/134 (93.28%) vs 117/134 (87.31%)` (`29806625` vs `29795363`), Seen 140 `127/140 (90.71%) vs 118/140 (84.29%)`, Unseen `5×512` `92.07% vs 86.88%`.
   - **Incident Reconciliation (`29791004` vs `29806625`):** The earlier timed-out job `29791004` (`123/134`) and clean rerun `29806625` (`125/134`) loaded identical merged HF weights (`FORENSIC_COVGPO_AND_S1.json`, `29858549`); the 2-game delta reflects `T=0.4` vLLM V1 batching variance. Both records are retained transparently, and the unified `W3` protocol adds deterministic greedy `T=0.0` alongside `T=0.4` multi-seed evaluation.
2. **ALFWorld 1.5B `Q1` Placebo (`s1`, `29835438`, `Snellius gpu_h100`, Completed `14h15m` & Archived):**
   - `AUC(5–60) = 27.41%` vs same-seed/same-host `r2 s1 = 44.40%` (`-16.99 pp`); `Late(100–150) = 81.45%` vs `r2 s1 = 88.99%` (`-7.54 pp`); `step150 = 85.90%`. (`Q1 s2–s3` remain unstarted.)
3. **ALFWorld `donor-matched SIL-style` Calibration Sweep (`s0`, `29836658/59/60`, Completed):**
   - Pre-registered `mean(val @ 20,25,30)` selected **`α = 0.031171`** (`a20 = 28.10%` vs `a05 = 23.43%`, `a10 = 19.80%`; locked in `prereg_sil_alpha_locked.json`, SHA256 `4f2bdd1933ccb74df30f74f0aed8b94a566e2aac70078987c8fdfbc910c64b44`).
   - **Deviation Log:** Sweep evaluation checkpoints used `step 5..30` / `50` checks rather than the originally drafted `step 15/30` drift check; disclosed transparently in Appendix. (`SIL s1–s3` remain unstarted.)
4. **ALFWorld `Qwen2.5-7B-Instruct` `4×H100` Smoke5 + Resume56 Gate (`29835069`, Passed):**
   - `A7_7B_RESUME56_PASS.json`: physical NVML peak `79.26 / 93.10 GiB (85.13%)`, `13.84 GiB` free, `466.7 s/it` (`~20.2h / ~81 H100h` per 150-step run), `all_ranks_finite = 1.0`, full cursor & 4-step donor-window recovery verified (`step 5 → 6`). Full confirmation runs (`s1–s2`) remain unstarted.
5. **WebShop 1.5B Core & Mechanism Runs (`Snellius gpu_h100`, 18/24 Completed & Archived; Sealed 512-Family Test Set Strictly UNBLINDED):**
   - Non-sealed built-in `val/success_rate` (`s3–s6`, 4-seed `Late(100–150)` means): `v3.3 = 68.72%`, `GiGPO = 65.38%`, `B1-③ = 63.01%`, `CovGPO = 35.11%` (`s3=66.0%, s4=73.4%, s5=0.4%, s6=1.2%`; forensic audit `29858549` confirmed zero code bug—under our 15-step `10/0` adaptation, `C2` awards `+1.0` to wrong terminal `Buy Now` transitions, driving `s5/s6` into a 4-step premature-buy absorbing state).
   - Newly completed `s3` decomposition runs (`29837057` `B1-①`, `29837058` `FMD-only`): `s3` `Late(100–150)` ordering `v3.3 (72.46%) > B1-① (69.99%) > FMD-only (61.91%) ≈ GiGPO (61.33%) > B1-③ (56.05%)`. (`s4–s6` of `B1-①` and `FMD-only` remain unstarted.)
6. **Zero-SBU Offline & H800 Workstation Diagnostics:**
   - `C1b` harsh 7-regex parser dropout (`s1`, 91,879 actions): `10% / 20% / 30%` all-step miss → Spearman `r = 0.8772 / 0.7407 / 0.6392`, sign-flip `4.48% / 9.42% / 12.98%`.
   - `C3` 4-seed WebShop `ready` FDP (`37,183` episodes, 5,000 episode-cluster bootstraps): **`13.53% [95% CI: 13.18%, 13.88%]`**.
   - `E-AGNOSTIC` zero-domain-vocabulary abstraction spectrum (`94,801` real ALFWorld `s0` actions): `verb_goal_only` (0 regexes) achieves `70.09%` sign agreement (`82.0%` reuse, `99.2%` AF coverage) vs `BGE-M3` stateless/cumulative `49.0%–53.3%` (chance).
   - 6-Model × 2-Family Base AF Generality Table (128 episodes each): `Qwen2.5-1.5B` (~69–75%), `Qwen2.5-3B` (`base=25.00%, AF=56.25%`), `Qwen2.5-Coder-3B` (`12.50%, 68.75%`), `Qwen2.5-7B` (`12.50%, 62.50%`), `Qwen3-1.7B` (`9.38%, 81.25%`), `Qwen3-8B` (`16.41%, 75.00%`) — all pass `Gate S-Base`.
   - In-progress H800 workstation `P2 drop30` (`s0`, online 30% harsh random parser dropout): currently at `step 62/150` (`step 60 val = 69.5%`; matched `steps 5–45` mean `34.02%` vs same-host clean `r2 s0 = 31.34%` and `GiGPO s0 = 23.43%`).

### 1.2 Strictly Unobserved Prospective Endpoints From This Commit
- All `ALFWorld` multi-seed `W3` external evaluations (`s2–s3` main, `CovGPO s1–s3`, `Q1 s1–s3`, `SIL s1–s3`, and `7B s1–s2`).
- All 4 full `Qwen2.5-7B-Instruct` confirmation runs (`s1–s2` × `r2` / `GiGPO`).
- All 6 remaining `WebShop` mechanism runs (`B1-①` & `FMD-only` × `s4–s6`) and `ws-b43-s3`.
- **The entire sealed 512-family `WebShop` `W4` evaluation (`24/24` checkpoints).**
- All `H800 workstation` `s2` kill-shot studies (`ALF r2 s2`, `GiGPO s2`, `GiGPO + Dynamic Sampling s2`, `verb_goal_only s2`) and `P2 drop30` final `step-150` endpoint.

---

## 2. Two-Cluster Allocation Architecture (`v9`: Pure Snellius H100 Core + Self-Contained H800 Mechanism Suite; A800 Retired)

The shared `4×A800` workstation is **retired from this campaign** due to multi-user contention and 80 GB VRAM overhead for 7B. All experiments are cleanly partitioned across **Snellius (`gpu_h100`)** and the dedicated **`3×H800` workstation** with **ZERO cross-hardware confounding in any primary or mechanism comparison**:

### 2.1 Snellius `gpu_h100` — 100% Pure Same-Hardware Main, Mechanism, 7B & Eval Matrix
- **Hard Budget Cap:** `≤ 1,500 H100h` realized across the ICML 2027 campaign (`~545 H100h` realized to date; `~611 H100h` planned below → projected total **`~1,156 H100h`**, retaining **`~344 H100h`** safety reserve).
- **Queue Etiquette:** Maintain `≤ 8` active/pending GPU jobs and `≤ 20` GPUs simultaneously on shared account queues.
- **Full Snellius Matrix (Zero Cross-Hardware Mixing):**
  1. **ALFWorld 1.5B (`15/15` runs, all `2×H100`, 150 steps):** `r2`, `GiGPO [beta=0]`, `CovGPO`, `Q1`, `donor-matched SIL-style (α=0.031171)` across `s1, s2, s3`.
     - Remaining: `Q1 s2–s3` (`~57 H100h`) + `SIL s1–s3` (`~87 H100h`).
  2. **WebShop 1.5B (`24/24` runs, all `2×H100`, 150 steps):** `v3.3`, `GiGPO`, `CovGPO`, `B1-③`, `B1-①`, `FMD-only` across `s3, s4, s5, s6`.
     - Remaining: `B1-① s4–s6` + `FMD-only s4–s6` (`6 runs × ~12 H100h ≈ 72 H100h`). Promoted cleanly within `Gate 0-v4`'s budget clause because measured `T_ws ≈ 12–14 H100h/run` and `T_7b ≈ 81 H100h/run` easily satisfy `≤ 1,500 H100h`.
  3. **ALFWorld 7B (`4/4` runs, all `4×H100 94GB`, 150 steps):** `Qwen2.5-7B-Instruct` `r2` vs `GiGPO [method=gradus, beta=0.0]` across `s1, s2` (`save_freq=5, resume_mode=auto, TP=2, FSDP=4`; `4 × ~81 ≈ 324 H100h`).
  4. **All Primary & Mechanism Evaluations (`100% Snellius 1×H100`, `~71 H100h`):**
     - `ws-b43-s3` (`~1 H100h`, strictly non-sealed training tasks, 0 overlap asserted against `webshop_sealed_512_manifest.json`).
     - **`W3` ALFWorld Unified External Evaluations (`15/15` 1.5B + `4/4` 7B):** Covers **BOTH** original `Gate 0-A` endpoints (**fixed step-150 Unseen 134, `5×512` Unseen, Seen 140**) AND deterministic/multi-seed `eval_alfworld_unified.py` (**greedy `T=0.0` Unseen 134 + `5×134` `T=0.4`**), reported in separate clearly labeled columns.
     - **`W4` WebShop Sealed 512-Family Evaluation (`24/24` checkpoints):** Strictly locked until `2027-01-04–06` (one-shot unblinding).

- **Snellius Submission Waves:**
  - **Wave A (~24h wall-clock, `~235 H100h`):** Batch A1 (`7` jobs, `19` GPUs): `alf-7b-r2-s1`, `alf-7b-gigpo-s1`, `ws-b11-s4`, `ws-b11-s5`, `ws-fmd-s4`, `ws-fmd-s5`, `ws-b43-s3`. Batch A2 (immediately as `s4/s5` finish in ~6h): `ws-b11-s6`, `ws-fmd-s6` → **completes WebShop `24/24`!**
  - **Wave B (~24–30h wall-clock, `~306 H100h`):** `7` jobs (`18` GPUs): `alf-7b-r2-s2`, `alf-7b-gigpo-s2`, `alf-q1-s2`, `alf-q1-s3`, `alf-sil-s1`, `alf-sil-s2`, `alf-sil-s3` → **completes ALFWorld 1.5B `15/15` + 7B `4/4`!**
  - **Wave C (`~70 H100h`):** Rolling `W3` on Snellius `1×H100` (target `~12/04–12/05`); `W4` strictly held for `2027-01-04–06`.

### 2.2 Dedicated `3×H800` Workstation (0 SBU) — Self-Contained Same-Host Mechanism & Robustness Suite
All runs below are evaluated **strictly within the H800 workstation against same-host H800 controls** (never cross-mixed with Snellius H100 arms):
1. **GPUs `0,1` — Item 1 (`P2 drop30`, in progress, ~9h remaining):** Complete `s0` online 30% harsh random parser dropout RL to step 150, paired against same-host H800 clean `s0 r2` & `s0 GiGPO`.
2. **GPUs `0,1` — Item 2 (`ALFWorld s2` Same-Host Kill-Shot Quartet, `~63h ≈ 2.6 days`):**
   - **`ALF r2 s2` (H800, ~15h):** Clean same-host anchor (and optional cross-cluster training-parity check against Snellius `r2 s2`).
   - **`ALF GiGPO s2` (H800, ~15h):** Clean same-host baseline.
   - **`ALF GiGPO + Dynamic Sampling s2` (H800, ~18h):** DAPO-style resampling of zero-variance/AF groups under **strictly matched total generated rollout budget (counting every discarded rollout)**. Before launch, lock exact filter rule (standard zero-variance filter vs AF-only filter) and log total rollouts, total tokens, env steps, optimizer updates, and wall-clock GPU-hours.
   - **`ALF verb_goal_only s2` (H800, ~15h):** End-to-end online RL using the zero-domain-vocabulary, 0-regex `verb_goal_only` state abstraction proxy (`E-AGNOSTIC`), directly testing parser-free generalizability against same-host `r2 s2` and `GiGPO s2`.
3. **GPUs `0,1` — Optional Bonus (Strictly Calendar-Gated After Items 1–2, Never Blocking `12/20` Draft):**
   - `Qwen2.5-3B-Instruct` ALFWorld `s1` (`r2` vs `GiGPO`, `~35h`, 3-point scaling `1.5B → 3B → 7B`), **or** `CovGPO` WebShop 30-step fairness sensitivity (`s3` 1 pair, `~15h`).
4. **GPU `2` (`1×H800`):** Step-150 external evaluations for all H800-trained runs (`P2 drop30` + `s2` quartet) + Toy-Shop exact DP verification.

---

## 3. Hardened Mechanical Decision Criteria (`Outcome A / B / C` & `W4` Unblinding)

All quantitative thresholds from `Gate 0-A`, `Gate 0-W`, `Gate 0-v4`, and `Gate 0-v4.1` remain **unchanged**; this addendum closes the one remaining underspecified clause (`"positive seed-level trend"`) strictly while `W4` is still blind:

1. **ALFWorld `Gate 0-A` + Mechanism Gates (`s1–s3`, `n = 3`, Pure H100 `W3`):**
   - `r2` vs `GiGPO`: `mean_3seed(r2 − GiGPO) ≥ +2.0 pp` with `3/3` positive, **OR** `≥ +3.0 pp` with `2/3` positive and no seed `< -1.0 pp` on step-150 Unseen 134 (and verified consistent on `5×512` Unseen).
   - `r2 > Q1`: `mean_3seed(r2 − Q1) ≥ +1.5 pp` (`≥ 2/3` positive) on step-150 Unseen 134, **OR** `mean_3seed(r2 − Q1) ≥ +4.0 pp` (`3/3` positive) on `AUC(5–60)` AND `≥ +0.5 pp` on step-150 Unseen 134.
   - `CovGPO` Non-Dominance: per `Gate 0-v4.1 §1.1`.
   - `donor-matched SIL-style` (`s1–s3`): reported directly alongside `r2` on both early `AUC(5–60)` and step-150 endpoints (same-host H100).
   - `7B` (`s1–s2`, `n = 2`, Pure H100): reported per-pair for early `AUC(5–60)` and step-150 Unseen 134 / `5×512` directional consistency & effect sizes (no `n=2` formal p-values).
2. **WebShop `W4` Sealed 512-Family Decision Rules (`s3–s6`, `n = 4`, Pure H100, One-Shot Unblinding `2027-01-04–06`):**
   - **Pre-Unblinding Audit:** Verify manifest SHA256 (`webshop_sealed_512_manifest.json`), zero intersection between all `24` training trajectories and the 512 sealed families, and fixed `step-150` actor hashes for all 24 arms.
   - **Outcome A (Dual-Domain Method + Mechanism):** ALFWorld passes Gate 0-A + `r2 > Q1` + `CovGPO` non-dominant **AND** WebShop sealed 512-family achieves:
     - `mean_4seed(v3.3 − GiGPO) ≥ +2.0 pp` with **positive seed-level trend = at least `3/4` seeds positive and no seed `< -1.5 pp`**;
     - `mean_4seed(v3.3 − B1-③) > +1.5 pp`;
     - `mean_4seed(v3.3 − CovGPO) ≥ -0.5 pp`.
     - `B1-①` and `FMD-only` decompose forward-progress vs FMD contributions across all 4 seeds (`s3–s6`).
   - **Outcome B (Lead-Domain Method + Cross-Domain Mechanism/Boundary):** ALFWorld passes Gate 0-A + `r2 > Q1` + `CovGPO` non-dominant **AND** WebShop provides positive discriminating mechanism/boundary evidence (consistent across `B1-①`/`FMD`/`B1-③`, `v3.5` / `2×2` cross-rule, Toy-Shop DP proposition, and `B4-2`/`B4-3` empirical directions). Inconclusive/underpowered nulls do **not** qualify as Outcome B.
   - **Outcome C (HOLD):** Neither A nor B holds → do NOT submit to ICML 2027; never alter seeds, checkpoints, metrics, or post-hoc re-label C as B.
3. **Strict Calendar Preservation:**
   - All training stops no later than **`2027-01-03 23:59 UTC`** (projected actual completion `~2026-12-06`).
   - Sealed `W4` unblinding remains locked to **`2027-01-04–06`** (no early peeking while spare GPU time exists). Both Branch A and Branch B titles/abstracts/conclusions and full non-sealed table scripts will be pre-drafted and dry-run by **`2026-12-20`**.

---

## 4. Scientific Framing, Disclosures & ICML 2027 Submission Schedule

1. **`CovGPO` Protocol Transparency:** Label WebShop baseline explicitly as `CovGPO (15-step, binary 10/0, same-budget adaptation)`. Disclose that the original paper (§8.6) describes 15-step continuous matching reward while the authors' public `1.5B` WebShop script uses 30-step GiGPO; `s5/s6` 4-step premature-buy collapse explains our same-budget adaptation only.
2. **`SIL` Protocol Transparency:** Report explicitly as `donor-matched SIL-style (α=0.031171)` with exact NLL loss, donor window, sampling, and `s0` sweep calibration log.
3. **Theory Scope Transparency:** Prove the **Voluntary-Termination Gradient-Inversion Proposition** in finite-horizon Toy-Shop (fixed state, fixed downstream policy, explicit AF entry probability, exact parameter region where AF auxiliary update sign opposes true `Q(Buy) − Q(Continue)`). Contrast explicitly against `CovGPO §7.10` mixed-group progress/reward conflict; do **not** claim the local proposition uniquely derives all 5 general switches (`v3.3` vs `v3.5`) or full clipped PPO gradient inversion.
4. **ICML 2027 Hard Milestones (General Track):**
   - `2026-12-06`: Target completion of all Snellius + H800 training and `W3` external evaluations; ICML 2027 anonymous LaTeX template + `intro/related/method/setup` + Figure 1 + Toy-Shop proposition draft complete.
   - `2026-12-20`: Complete 8-page anonymous internal review draft (pre-written Branch A & B abstracts/conclusions; `W4` table schema verified on non-sealed data) + full internal `CCFA` peer review pass.
   - `2026-12-31`: Verify all authors' OpenReview / DBLP profiles and reciprocal reviewer eligibility.
   - `2027-01-03`: Hard training freeze.
   - `2027-01-04–06`: One-shot `W4` sealed 512-family evaluation & mechanical `A/B/C` verdict.
   - `2027-01-08`: ICML 2027 submission portal opens.
   - `2027-01-14 23:59 AoE`: Substantive Abstract, Author List, and Reciprocal Reviewer freeze (reviewing window `2027-02-24–03-16`).
   - `2027-01-22 23:59 AoE`: Final anonymous single-PDF submission (≤8 pages main text incl. figures/tables; unlimited references + mandatory **Impact Statement** + truthful **AI Disclosure Statement** documenting LLM-assisted planning, code/script review, analysis, and author verification).
