<p align="center">
  <img src="assets/header.jpg" alt="twopm-silicon — Two-Part Medical Expenditure Models & Stratified-PSU Rao-Wu Bootstrap in Raw ARM64 NEON" width="100%">
</p>

# `twopm-silicon`

**Two-Part Medical Expenditure Models (Survey-Weighted Logit + Gamma-Log GLM, Continuous & Mutually Exclusive Categorical Average Marginal Effects, Manning–Mullahy Modified Park & Pregibon Link Diagnostics, and Complex-Survey Stratified-PSU Rao–Wu Bootstrap) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/twopm_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**33,144 bytes / 32.37 KiB**, **3,588 instructions**, **374 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_twopm.py`) with **zero C compiler, zero assembler, zero linker, and zero imported `libc`/`libm` symbols** (`nm -u` returns `no symbols` with `rc = 0`; the Mach-O header carries only the dyld-required `/usr/lib/libSystem.B.dylib` load command with zero symbol bindings). Every OS interaction — `open`, `fstat64`, bounded private `read` into `MAP_PRIVATE | MAP_ANON` RAM, TOCTOU-free `ftruncate`, checked `write`/`close`, anonymous workspace allocation, stdout decimal printing, and process exit — invokes XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/twopm_benchmark.png" alt="MEPS 2024 Two-Part Medical Spending Unconditional AMEs with 95% Rao-Wu CIs, Extensive vs Intensive Margin Decomposition, and B=500 Bootstrap Latency on Apple Silicon" width="100%">
</p>

---

## Primary-Source Federal Microdata & Pinned Provenance

Zero synthetic or mock data. Every empirical estimate traces directly to the pinned federal public-use microdata file verified read-only via `scripts/fetch_data.py --verify` (exact-set manifest + filesystem check) and `data/manifest.json`:

- **Source:** AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Public Use File (`HC-256`)
  - Official URL: `https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip` (member `h256.dta`)
- **Explicit Sample Construction & Codebook Cleaning (`scripts/fetch_data.py`):**
  1. `19,140` raw persons in `h256.dta` (`105` strata / `264` PSUs)
  2. Drop `457` zero-weight rows (`PERWT24F <= 0`) → `18,683` positive-weight persons (all ages; `105` strata / `264` PSUs)
  3. Restrict to civilian non-institutionalized adults (`AGELAST >= 18`) because MEPS adult priority chronic condition flags (`HIBPDX`, `CHDDX`) are coded `-1` (*Inapplicable*) for ages `< 18` → `15,126` positive-weight adults (`105` strata / `264` PSUs)
  4. Resolve perceived health across panels (`RTHLTH53` → `RTHLTH42` → `RTHLTH31`) and drop `155` adults with AHRQ codebook missingness codes (`-1` Inapplicable, `-7` Refused, `-8` Don't Know, `-15` Cannot Be Computed) across health status or chronic conditions → **`14,971` analysis adults** representing **263.94 million** U.S. adults
- **Complex Survey Design Structure:** **`105` variance strata (`VARSTR`)**, **`264` Primary Sampling Units (`VARPSU`)**, **zero singleton strata** (`2` to `5` PSUs per stratum). **Zero strata or PSUs are lost** relative to the full `19,140`-person MEPS HC-256 file (`105` strata / `264` PSUs throughout), preserving the exact full-file stratum/PSU design for the adult subpopulation. Survey-weighted positive annual spending rate (`TOTEXP24 > 0`): **`85.45%`** (`13,085` positive / `1,886` zero), unconditional weighted mean **`$9,691.43`**, conditional weighted mean **`$11,341.37`**.

### Pinned SHA-256 Receipts (`data/manifest.json`)

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `data/raw/h256dta.zip` | `5,793,875` | `81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5` |
| `data/meps_2024_twopm.csv` (LF) | `1,323,656` | `03a57dcc4e43c4a825b3a9812f51a82f67b8511b1f7cf62a6cef8269ceb79b50` |

### Methodological References
1. Duan, N., Manning, W. G., Morris, C. N., & Newhouse, J. P. (1983). *A Comparison of Alternative Models for the Demand for Medical Care*. Journal of Business & Economic Statistics, 1(2), 115–126.
2. Manning, W. G., & Mullahy, J. (2001). *Estimating Log Models: To Transform or Not to Transform?* Journal of Health Economics, 20(4), 461–494.
3. Belotti, F., Deb, P., Manning, W. G., & Norton, E. C. (2015). *`twopm`: Two-Part Models*. Stata Journal, 15(1), 3–20.
4. Pregibon, D. (1980). *Goodness of Link Tests for Generalized Linear Models*. Journal of the Royal Statistical Society: Series C (Applied Statistics), 29(1), 15–23.
5. Rao, J. N. K., & Wu, C. F. J. (1988). *Resampling Inference with Complex Survey Data*. JASA, 83(401), 231–241; Rao, J. N. K., Wu, C. F. J., & Yue, K. (1992). *Some Recent Work on Resampling Methods for Complex Surveys*. Survey Methodology, 18(2), 209–217.

---

## Health-Economics Model & Raw ARM64+NEON Architecture

All five analytical stages execute inside the single `32.37 KiB` `dist/twopm_arm64` binary:

1. **Part 1 — Extensive Margin (Survey-Weighted Logistic Regression):**
   $$p(\mathbf{x}_i) = \Pr(Y_i > 0 \mid \mathbf{x}_i) = \Lambda(\mathbf{x}_i^\top \boldsymbol{\beta}_1) = \frac{1}{1 + e^{-\mathbf{x}_i^\top \boldsymbol{\beta}_1}}$$
   Solved by damped Newton–Raphson IRLS with overflow-safe log-likelihood $\ell_1(\boldsymbol{\beta}_1) = \sum_i \tilde{w}_i [d_i \eta_{1i} - \max(\eta_{1i}, 0) - \ln(1 + e^{-|\eta_{1i}|})]$ fusing `p` and `ll` into a single hoisted NEON `exp_2d` + subnormal-safe `_ln_2d` + `bsl.16b` pass, 4-column-blocked 2×-unrolled `fmla.2d` Fisher matrix assembly, and exact Cholesky (`L L^T`) solve (`9` iterations to `‖Δβ‖∞ < 1e-12`).
2. **Part 2 — Intensive Margin (Survey-Weighted Gamma GLM with Log Link on $Y > 0$):**
   $$\mu(\mathbf{x}_i) = \mathbb{E}[Y_i \mid Y_i > 0, \mathbf{x}_i] = \exp(\mathbf{x}_i^\top \boldsymbol{\beta}_2)$$
   Exploits two structural properties of Gamma-Log IRLS: (i) the Fisher scoring matrix $\mathbf{H}_2 = \mathbf{X}_+^\top \operatorname{diag}(\tilde{\mathbf{w}}_+) \mathbf{X}_+$ is **invariant across IRLS iterations**, so it is assembled and Cholesky-factored **only once per fit**, and (ii) using $y_i / \mu_i = y_i \exp(-\eta_{2i})$ eliminates every FP64 division (`fdiv.2d`) from the deviance and score residual pass (`16` iterations, exact Gamma deviance $D_2 = 28{,}266.464$, Pearson dispersion $\hat{\phi} = 5.110354$).
3. **Model Specification Diagnostics (Full Sample + Survey-Clustered Rao–Wu PSU Bootstrap):**
   - **Manning–Mullahy (2001) Modified Park Test:** Vectorized NEON `_ln_2d` WLS of $\ln\!\big((y_i - \hat{\mu}_i)^2\big)$ on $[1, \ln(\hat{\mu}_i)]$ over $Y_i > 0$ ($\lambda = 0$ Gaussian, $\lambda = 1$ Poisson, $\lambda = 2$ Gamma, $\lambda = 3$ Inverse Gaussian), reporting both the unclustered WLS SE and the survey-clustered Rao–Wu PSU bootstrap SE and 95% CI.
   - **Pregibon (1980) Link Test:** Refits a 3-parameter survey-weighted Gamma-Log GLM of $Y_i$ on $[1, \hat{\eta}_{2i}, \hat{\eta}_{2i}^2]$ using `_fit_gamma_log_irls`, reporting $\hat{\gamma}_2$, its unclustered Pearson-scaled SE/$z$, and its survey-clustered Rao–Wu PSU bootstrap SE and 95% CI.
4. **Combined Unconditional Predictions & Mutually Exclusive Categorical / Continuous AMEs:**
   $$\hat{\mathbb{E}}[Y_i \mid \mathbf{x}_i] = \hat{p}_i \hat{\mu}_i$$
   - **Continuous covariates (`age_10`, per +10 years):** $\text{AME}_k = \frac{1}{W} \sum_i w_i \big[\hat{p}_i(1-\hat{p}_i)\hat{\beta}_{1k}\hat{\mu}_i + \hat{p}_i\hat{\mu}_i\hat{\beta}_{2k}\big]$.
   - **Standalone binary covariates (`female`, `diabetes`, `hypertension`, `chd`; `0 → 1`):** $\text{AME}_k = \frac{1}{W} \sum_i w_i \big[\Lambda(\eta_{1i}^{(1)})\exp(\eta_{2i}^{(1)}) - \Lambda(\eta_{1i}^{(0)})\exp(\eta_{2i}^{(0)})\big]$, evaluated with zero `exp_2d` calls inside the row loop and one `fdiv.2d` per pair.
   - **Mutually exclusive multi-level categorical dummy groups (`cat_group[32]` in `TWPMIN02` header):** For insurance (`ins_public`, `ins_uninsured` vs. Any Private), income (`pov_poor_near`, `pov_low` vs. Middle/High $\ge 200\%$ FPL), and perceived health (`health_good`, `health_fair_poor` vs. Excellent/Very Good), each contrast sets the target indicator $= 1$ **and clears all mutually exclusive sibling indicators in the group to $0$**, contrasted against setting **all** indicators in that group to $0$ (true reference category), sharing precomputed $(q_{\text{ref}}, \mu_{\text{ref}}, \text{ey}_{\text{ref}})$ across the group in branchless NEON `.2d`.
5. **Complex-Survey Stratified-Cluster Rao–Wu PSU Resampling (`B = 500`, `SplitMix64`):**
   For each stratum $h \in \{1, \dots, 105\}$ with $n_h \in [2, 5]$ PSUs, draws $m_h = n_h - 1$ PSUs with replacement (`seed = 20261224`), rescaling weights by $w_i^{(b)} = \tilde{w}_i \frac{n_h}{n_h - 1} m_{h,c}^*$ (strictly non-negative; exact Taylor linearization variance equivalence for linear totals/means and asymptotic equivalence for smooth nonlinear functionals such as GLM MLEs, AMEs, Park, and Pregibon). Compacts active PSUs via 32-byte `ldp q / stp q`, warm-starts Part 1, Part 2, and Pregibon IRLS, refits all `B = 500` full two-part models + categorical AMEs + Park + Pregibon diagnostics, and computes exact `ddof = 1` SEs and linear-interpolated 95% CIs via in-place heapsort.

---

## Empirical Findings — AHRQ MEPS 2024 (`N = 14,971` Adults, `B = 500` Rao–Wu PSU)

All numbers below are taken verbatim from `data/benchmark_results.json` (reference categories: Male, Any Private Insurance `INSCOV24=1`, Middle/High Income `>=200% FPL`, Excellent/Very Good Perceived Health):

| Covariate | Part 1 Logit $\hat{\beta}_1$ (`SE`) | Part 2 Gamma-Log $\hat{\beta}_2$ (`SE`) | Combined Unconditional AME (USD/yr) | Rao–Wu SE | 95% Rao–Wu CI (USD/yr) |
| :--- | :---: | :---: | ---: | ---: | :---: |
| **Intercept / Predicted Mean $\hat{\mathbb{E}}[Y]$*** | `0.4824` (`0.1203`) | `7.8680` (`0.0775`) | **`$9,886.86`** | `$262.35` | `[$9,421.38, $10,472.82]` |
| **Age (+10 yrs, cont.)** | `+0.2399` (`0.0244`) | `+0.1614` (`0.0140`) | **`+$1,756.00`** | `$138.71` | `[+$1,476.19, +$2,027.77]` |
| **Female (vs. Male)** | `+0.7157` (`0.0698`) | `+0.2778` (`0.0407`) | **`+$3,198.96`** | `$411.23` | `[+$2,417.38, +$3,998.72]` |
| **Public Ins. (vs. Private)** | `-0.4397` (`0.1083`) | `-0.2025` (`0.0599`) | **`-$2,335.37`** | `$602.41` | `[-$3,456.92, -$1,163.57]` |
| **Uninsured (vs. Private)** | `-2.0806` (`0.0954`) | `-1.1538` (`0.1180`) | **`-$8,518.91`** | `$501.55` | `[-$9,528.16, -$7,540.69]` |
| **Poor/Near-Poor (`<125%` FPL)** | `-0.2961` (`0.1017`) | `-0.0104` (`0.0840`) | **`-$314.95`** | `$828.07` | `[-$2,059.10, +$1,274.45]` |
| **Low Income (`125–199%` FPL)** | `-0.4896` (`0.1173`) | `-0.2218` (`0.0642`) | **`-$2,333.26`** | `$545.04` | `[-$3,366.80, -$1,182.86]` |
| **Good Health (vs. Exc/VG)** | `+0.0941` (`0.0762`) | `+0.4420` (`0.0562`) | **`+$3,662.38`** | `$506.79` | `[+$2,716.63, +$4,674.42]` |
| **Fair/Poor Health (vs. Exc/VG)** | `+0.7855` (`0.1324`) | `+1.0928` (`0.0631`) | **`+$13,781.59`** | `$1,174.10` | `[+$11,528.18, +$16,123.52]` |
| **Diabetes (`DIABDX_M18`)** | `+0.7101` (`0.1650`) | `+0.2932` (`0.0534`) | **`+$3,637.08`** | `$620.95` | `[+$2,540.39, +$4,892.70]` |
| **Hypertension (`HIBPDX`)** | `+0.9807` (`0.1108`) | `+0.1576` (`0.0495`) | **`+$2,178.47`** | `$507.46` | `[+$1,265.73, +$3,203.73]` |
| **Coronary Heart Dis. (`CHDDX`)** | `+1.0224` (`0.3282`) | `+0.3802` (`0.0594`) | **`+$5,078.54`** | `$827.12` | `[+$3,601.64, +$6,807.25]` |

*\*Row 1 reports the Part 1 and Part 2 model intercepts ($\hat{\beta}_{1,0}, \hat{\beta}_{2,0}$) in columns 1–2 and the unconditional population predicted mean $\hat{\mathbb{E}}[Y] = \$9,886.86$ (vs. observed weighted mean $\$9,691.43$, a `+2.0%` calibration gap discussed below) in columns 3–5.*

### Specification Diagnostics (Full Sample + Survey-Clustered Rao–Wu PSU Inference)
- **Part 1 Log-Likelihood ($\ell_1$, normalized weights):** `-5,044.076192` (`9` IRLS iterations)
- **Part 2 Gamma Deviance ($D_2$) & Pearson Dispersion ($\hat{\phi}$):** `28,266.464485`, $\hat{\phi} = 5.110354$ (`16` IRLS iterations)
- **Manning–Mullahy Modified Park Test:** $\hat{\alpha} = 0.807662$, **$\hat{\lambda} = 1.817488$** (unclustered WLS `SE = 0.025506`; **survey-clustered Rao–Wu PSU `SE = 0.037600`, 95% CI `[1.7509, 1.9046]`**). Both unclustered (`7.16` SE below `2.0`) and survey-clustered (`95% CI` upper bound `1.9046 < 2.0`) inference **statistically reject exact $\lambda = 2$**; however, $\hat{\lambda} \approx 1.82$ sits far closer to Gamma ($\lambda = 2$) than to Poisson ($\lambda = 1$) or Inverse Gaussian ($\lambda = 3$), supporting Gamma as a working quasi-likelihood variance family rather than an exact variance identity.
- **Pregibon Link Test (`Gamma-Log` on $[1, \hat{\eta}_2, \hat{\eta}_2^2]$):** $\hat{\gamma}_0 = -4.955640$, $\hat{\gamma}_1 = +2.090120$, **$\hat{\gamma}_2 = -0.059641$** (unclustered Pearson-scaled `SE = 0.030296`, `z = -1.9686`; **survey-clustered Rao–Wu PSU `SE = 0.020279`, 95% CI `[-0.1042, -0.0252]`**; `21` IRLS iterations). Under survey-clustered PSU inference, the 95% CI excludes zero, flagging mild nonlinear curvature in the linear index (discussed in **Scope & Limitations** below).

---

## Warmed, Rotating-Order Interleaved Benchmarks & True Relative Parity

All C baselines are **fully matched with zero artificial handicaps under strict IEEE-754 arithmetic (no `-ffast-math`)**: Scalar-C fuses Logit `ll + p`, precomputes and caches `(q, mu, ey)` across all AMEs (and shared `(q_ref, mu_ref, ey_ref)` per categorical group), and caches Park `log(r^2)`; Fair NEON-C (`baselines/c/twopm_c_simd.c`) uses explicit `<arm_neon.h>` intrinsics, `restrict` pointers, `__attribute__((noinline))` on the `O(N)` kernel subroutines (preventing outer-IRLS register-pressure `dup.2d` spills), matched 2×-unrolled multi-accumulator loops (`compute_eta_neon`, 8-accumulator `compute_grad_neon`, dual-accumulator `eval_gamma_dev_and_r_neon`), vectorized `neon_ln_2d` in Park, and branchless PSU compaction. Benchmarks run live on **Apple M5 Max** with **explicit warmup on both workloads** (`warmup = 3`, `reps = 11` for `B = 0`; `warmup = 1`, `reps = 5` for `B = 500`) and **rotating engine order** across repetitions (input read, validation, and workspace allocations strictly **outside** the `CNTVCT_EL0` timer; C baselines compiled with `Apple clang 21.0.0 -O3 -mcpu=native -Wall -Wextra -Werror` on macOS 27.3.1, `arm64`). Every number is taken verbatim from `data/benchmark_results.json`:

| Workload (`N = 14,971`, `P = 12`) | Raw ARM64 NEON (`32.4 KiB`, `0 libc`) | Fair NEON-C (`<arm_neon.h>`, `-O3 -mcpu=native`) | Fair Scalar-C (`-O3 -mcpu=native -fno-tree-vectorize`) | Python Oracle* | ARM64 vs Fair NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Point + Park + Pregibon + AMEs (`B = 0`, `n = 11`)** | `4.49 ms` | **`4.27 ms`** | `17.68 ms` | `70.94 ms` | **`0.95×`** | **`3.93×`** | **`15.79×`** |
| **Rao–Wu PSU Bootstrap (`B = 500`, incl. Park & Link, `n = 5`)** | `919.66 ms` (`544 /s`) | **`862.28 ms`** (`580 /s`) | `3,541.05 ms` (`141 /s`) | `3,214.03 ms` (`156 /s`) | **`0.94×`** | **`3.85×`** | **`3.49×`** |

*Fair-C Re-Audit Root-Cause Note (Apple M5 Max):* An earlier version of `baselines/c/twopm_c_simd.c` reported `1.07×` (`ARM64` over `NEON-C`) due to three compiler-level handicaps rather than a genuine machine-code edge: (1) missing `restrict` qualifiers across the hot NEON kernels, (2) 1× single-accumulator `compute_eta_neon`, `compute_grad_neon`, and `eval_gamma_dev_and_r_neon` loops (where Clang under strict IEEE-754 cannot reassociate a single accumulator to match ARM64's 2×-unrolled / 8-accumulator kernels), and (3) aggressive inlining of `eval_logit_ll_and_p_neon` and `eval_gamma_dev_and_r_neon` into the outer IRLS loops across function calls, causing LLVM LICM to spill NEON constants to GP registers and emit `15` (`Gamma`) and `31` (`Logit`) cross-domain `dup.2d v?, x?` reloads per pair inside the inner `O(N)` loops. Removing those handicaps under strict IEEE-754 `-O3 -mcpu=native` eliminated all Gamma `dup.2d` reloads (`15 → 0`) and shifted the live M5 Max ratio from `1.07×` to **`0.94×`** on `B = 500` (`0.95×` on `B = 0`) — Fair NEON-C is `6.7%` faster on `B = 500` and `5.1%` faster on `B = 0`.

*\*Python Oracle uses `statsmodels.GLM`/`WLS` (with verified `converged=True`) for the full-sample `B = 0` point & diagnostic fit, and matched NumPy Cholesky IRLS for the `B = 500` Rao–Wu PSU replicates (independently verified against `statsmodels` numerically on replicate 0 in `tests/test_parity.py`).*

### True Unfloored Relative Parity & Direct `--test-math` Accuracy (`data/benchmark_results.json`)

All parity numbers below report **true unfloored relative error** (`|a - b| / max(|b|, 1e-308)`) across both `B = 0` and `B = 500`, including Pregibon `link_b2_z` and bootstrapped Park/Pregibon CIs (ARM64 vs. Fair NEON-C overall `max_abs = 1.11e-11`, `max_rel = 6.19e-12`):

| Verification Suite | Core Point (`β1, β2, AME`) | Diagnostics (`ll1, D2, φ̂, Park, Link incl. z`) | `B = 500` Rao–Wu SEs & 95% CIs (incl. Park/Link) | Overall Max True Rel | Class |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARM64 vs. Fair NEON-C (`B = 500`)** | `2.41e-14` (`max_abs 1.09e-11`) | `6.19e-12` (`max_abs 1.11e-11`) | `9.00e-13` (`max_abs 1.09e-11`) | `6.19e-12` | **Class A** |
| **ARM64 vs. Scalar-C (`B = 500`)** | `2.40e-14` | `2.27e-10` | `1.33e-12` | `2.27e-10` | **Class A** |
| **ARM64 vs. Python Oracle (`B = 500`)** | `1.37e-12` | `1.81e-11` | `3.64e-13` | `1.81e-11` | **Class A** |

- **Direct `--test-math` (`M = 4,008` points via `dist/twopm_arm64 --test-math`, including IEEE-754 subnormals):**
  - `exp_2d` over `[-700, 700]` (inputs clamped to `[-700, 700]`): **`3.14e-16`** max relative error (**bit-exact `0.0`** vs NEON-C)
  - `ln_2d` over `[5e-324, 1e+300]` (branchless `2^54` subnormal normalization): **`3.82e-16`** max relative error (**bit-exact `0.0`** vs NEON-C); `ln_2d(5e-324) = -744.440072` (**`0.0 ULP`** max error across tested subnormals `5e-324` through `DBL_MIN`)

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/twopm_arm64`)

Selected live instructions from `dist/twopm_arm64` (`33,144 B`, `3,588` instructions, `374` NEON `.2d` opcodes, SHA-256 `4a3e2a2b5d9c7727...`):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001020` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc` symbols) |
| `0x10000189c` | `d53be009` | `mrs x9, CNTFRQ_EL0` | Live hardware timer frequency (`24,000,000 Hz`) |
| `0x1000018a8` | `d53be049` | `mrs x9, CNTVCT_EL0` | Compute-only virtual cycle counter |
| `0x10000198c` | `6eeae4e8` | `fcmgt.2d v8, v7, v10` | Branchless `y > 0` mask for NEON `ln_2d` |
| `0x100001994` | `6e6b1ce0` | `bsl.16b v0, v7, v11` | Branchless NEON vector lane selection |
| `0x100001b94` | `4e60cc85` | `fmla.2d v5, v4, v0` | Hoisted degree-12 Horner `exp_2d` polynomial |
| `0x100001bf4` | `4f745463` | `shl.2d v3, v3, #0x34` | IEEE-754 FP64 $2^k$ exponent reconstruction |
| `0x100002dd0` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Subnormal-safe `ln_2d` signed exponent extraction |
| `0x100002e54` | `4e61d884` | `scvtf.2d v4, v4` | Convert 2× int64 exponent $k \to$ FP64 |
| `0x10000365c` | `4ee0f8e0` | `fabs.2d v0, v7` | Overflow-safe Logit `|η|` range check & softplus |
| `0x1000036fc` | `6e6ae4e9` | `fcmge.2d v9, v7, v10` | Branchless `η >= 0` probability selection |

### Safety & Binary Hygiene Guarantees
- **Zero Imported `libc`/`libm` Symbols:** `nm -u dist/twopm_arm64` exits `0` with `no symbols`; valid ad-hoc `codesign -vvv`. The Mach-O header declares only the dyld-required `/usr/lib/libSystem.B.dylib` load command with zero symbol references.
- **Bounded Private Input Snapshot (Zero File-Backed `SIGBUS` / TOCTOU):** All three native engines read the input file via a partial-read `read()` loop into private anonymous memory (`MAP_PRIVATE | MAP_ANON`, capped at `256 MiB`) before validating headers, partitions, finiteness, and mutual exclusivity — preventing concurrent truncation `SIGBUS` or post-validation mutation.
- **Zero-TOCTOU Output Aliasing Guard & Checked `close()`:** Opens the output file with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), runs `fstat64(out_fd)` on the **opened fd**, compares `(st_dev, st_ino)` against input `(in_dev, in_ino)`, aborts with exit `4` **before** `ftruncate(out_fd, 0)` on direct/symlink/hardlink alias, handles partial writes, and checks `close(out_fd)` status (exit `5` on error).
- **Post-Compute Dispersion & IEEE-754 `0x7FF` Output Finiteness Guard:** Before opening the output path, all three engines verify strictly positive dispersion denominators and values (`w_pos_tot > P`, `phi_hat > 0`, `w_pos_tot > 3`, `link_phi > 0`, `link_b2_se > 0`) and sweep every single output double (`22 + 12*P` scalars and arrays, plus all `2*M` `--test-math` outputs) with the `0x7FF` exponent mask, aborting with exit `8` before touching disk if any output is non-finite.
- **Live `CNTFRQ_EL0` Accounting:** `dist/twopm_arm64` (`LC_BUILD_VERSION` macOS 14.0) reads `24,000,000 Hz`, while Apple clang 21 binaries read `1,000,000,000 Hz`; all binaries write their live `CNTFRQ_EL0` into the output header and convert ticks to nanoseconds with overflow-safe integer division + remainder arithmetic.
- **Deterministic Exit Codes (`1`–`8`), ALL verified in `pytest` across ARM64, NEON-C, and Scalar-C:** `1` invalid CLI arguments, `2` input open/fstat/short-file/read error, `3` corrupt header/bounds/overflow/size/stratum/PSU partition/invalid `B=1`, `bin_mask`, or `cat_group`, `4` output open error or direct/symlink/hardlink `(st_dev, st_ino)` alias before `ftruncate`, `5` fstat/ftruncate/write/close error, `6` input size `> 256 MiB` or anonymous `mmap`/allocation failure, `7` non-finite (`NaN`/`±Inf`) or domain violation (`y < 0`, `w <= 0`, zero/all positive spending, non-binary `{0,1}` value, or mutually exclusive categorical dummy overlap), `8` singular Fisher matrix, complete separation (`‖β‖∞ > 40`), IRLS non-convergence, non-positive dispersion, or any non-finite post-compute output.

---

## Scope, Limitations & Caveats

1. **Associational Cross-Sectional Estimates, Not Causal Insurance Effects:** The MEPS 2024 estimates (`ins_uninsured = -$8,519`, `ins_public = -$2,335`) are descriptive covariate-adjusted cross-sectional associations, **not** causal treatment effects of health insurance coverage. Insurance status reflects adverse selection, employment sorting, Medicaid eligibility triggered by health or income shocks, and unmeasured care-seeking preferences; causal identification requires randomized or quasi-experimental variation (e.g., OHIE, RAND HIE, or Medicaid expansion DiD).
2. **Specification Diagnostics & 2.0% Mean Calibration Gap Reported Verbatim:**
   - The Modified Park slope $\hat{\lambda} = 1.817$ (PSU 95% CI `[1.751, 1.905]`) rejects exact $\lambda = 2$, indicating heavy-tailed spending variance scaling slightly below $\mu^2$ while remaining much closer to Gamma than Poisson ($\lambda = 1$) or Inverse Gaussian ($\lambda = 3$).
   - The Pregibon Link Test quadratic term $\hat{\gamma}_2 = -0.0596$ (PSU 95% CI `[-0.1042, -0.0252]`) rejects zero under survey-clustered inference, flagging mild functional-form curvature (e.g., nonlinear age profiles or age $\times$ chronic-condition interactions) that a richer specification or generalized gamma / Box–Cox link could absorb; we retain the canonical parsimonious 12-covariate specification and report the diagnostic verbatim rather than p-hacking covariates.
   - The unconditional predicted mean (`$9,886.86`) sits **2.0% above** the observed weighted mean (`$9,691.43`). Because Part 1 (Logit) and Part 2 (non-canonical log-link Gamma GLM) are estimated separately, the sample average of the product $\hat{p}_i \hat{\mu}_i$ is not algebraically constrained to equal $\bar{Y}$ identically on right-skewed expenditure data.
3. **Civilian Non-Institutionalized Adult Scope (`18+`) & Covariate Scaling Guard:** MEPS `HC-256` covers the U.S. civilian non-institutionalized population and excludes nursing-home residents, incarcerated individuals, and active-duty military; restricting to `AGELAST >= 18` (`N = 14,971`) ensures complete adult chronic-condition reporting (`HIBPDX`, `CHDDX`) while retaining all `105` strata and `264` PSUs of the full file. Separately, the IRLS separation guard (`‖β‖∞ > 40`) assumes reasonably scaled covariates (such as `age/10` and `{0, 1}` indicators); badly scaled predictors (e.g., income in raw dollars) should be standardized before fitting. Also, `exp_2d` clamps inputs to `[-700, 700]` (matching the IRLS `|η| <= 300` guard).
4. **Honest Benchmark Interpretation vs. Fair `-O3 -mcpu=native` NEON-C:** Under properly warmed, rotating-order interleaved execution on Apple M5 Max against fully matched strict-IEEE-754 C baselines, clang `-O3 -mcpu=native` NEON-C edges out our `32.4 KiB` raw ARM64+NEON binary by **`5.1%`** on `B = 0` (`4.27 ms` vs `4.49 ms`, ratio `0.95×`) and **`6.7%`** on `B = 500` (`862.28 ms` vs `919.66 ms`, ratio `0.94×`), while raw ARM64 still beats fair Scalar-C by **`3.85×–3.93×`** and Python by **`3.49×–15.79×`**. Raw ARM64 and Fair NEON-C achieve near-parity SIMD throughput, with LLVM's register allocation and dual-accumulator instruction scheduling holding a ~5%–7% edge.
5. **Hardware & OS Portability:** `dist/twopm_arm64` targets macOS Apple Silicon (`arm64` XNU Mach-O) only; `baselines/c/twopm_c.c` guards `CNTVCT_EL0` with `#if defined(__aarch64__)` and falls back cleanly to `CLOCK_MONOTONIC` on non-ARM64 platforms.

---

## Reproducibility & Local Verification

All verification runs **100% locally ($0 CI spend, zero `.github/workflows`)**:

```bash
# 1. Verify pinned MEPS 2024 HC-256 dataset & exact-set manifest (read-only default)
python3 scripts/fetch_data.py --verify

# 2. Run the full 6-gate local verification suite (manifest, Mach-O hygiene,
#    C baseline builds, pytest parity/exit-codes 1..8/aliasing, README-vs-JSON receipts & ruff)
bash scripts/verify.sh

# 3. Re-run warmed rotating-order benchmarks & regenerate visuals
.venv/bin/python scripts/benchmark_and_plot.py
.venv/bin/python scripts/render_header.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (twopm-silicon):** **No for general production (`0.94×` on `B = 500`, `0.95×` on `B = 0` — matched Fair NEON-C / LLVM wins by 5%–7%) — Rust / C with explicit NEON intrinsics is the clear pragmatic choice.** Once `restrict` pointers, `noinline` `O(N)` kernel boundaries (preventing outer-IRLS `dup.2d` register spills), and matched 2×-unrolled multi-accumulator loops are applied under strict IEEE-754 `-O3 -mcpu=native`, Clang NEON-C beats raw ARM64 by `6.7%` on `B = 500` (`862.28 ms` vs `919.66 ms`) with identical Class A parity (`max_rel = 6.19e-12`) plus cross-platform portability and trivial multi-core bootstrap scaling. Virtually all of the speedup over scalar C (`3.85×`) and Python (`3.49×` at `B = 500`, `15.79×` at `B = 0`) comes from algorithmic design and 128-bit NEON vectorization. Raw ARM64+NEON's distinct value here is the `33,144 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`AHRQ MEPS 2024 Logit+Gamma Two-Part + B=500 Boot`) | `919.66 ms` (`1.00×`) | **`862.28 ms`** (**`0.94×`**) | `3,541.05 ms` (`3.85×`) | `3,214.03 ms` (`3.49×` vs Python NumPy; `15.79×` at `B = 0`) |
| **Binary Footprint & Imports** | **`33,144 B`**, `374` NEON `.2d` ops, **`0` libc/libm imports** | `51,312 B` (`clang`/LLVM; same backend as `rustc`) | `51,096 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
