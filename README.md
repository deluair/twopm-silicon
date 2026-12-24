<p align="center">
  <img src="assets/header.jpg" alt="twopm-silicon — Two-Part Medical Expenditure Models & Stratified-PSU Rao-Wu Bootstrap in Raw ARM64 NEON" width="100%">
</p>

# `twopm-silicon`

**Two-Part Medical Expenditure Models (Survey-Weighted Logit + Gamma-Log GLM, Continuous & Discrete Average Marginal Effects, Manning–Mullahy Modified Park & Pregibon Link Diagnostics, and Complex-Survey Stratified-PSU Rao–Wu Bootstrap) in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/twopm_arm64` is a standalone, ad-hoc signed macOS ARM64 Mach-O executable (**33,144 bytes / 32.37 KiB**, **3,148 instructions**, **327 genuine 128-bit FP64 NEON `.2d` opcodes**) emitted directly from pure Python (`silicon/build_twopm.py`) with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports**. Every OS interaction — file `open`/`fstat64`/`lseek`/`mmap`, TOCTOU-free `ftruncate`, anonymous workspace allocation, stdout decimal printing, and process exit — invokes XNU directly via `svc #0x80`.

<p align="center">
  <img src="assets/twopm_benchmark.png" alt="MEPS 2024 Two-Part Medical Spending Unconditional AMEs with 95% Rao-Wu CIs, Extensive vs Intensive Margin Decomposition, and B=500 Bootstrap Latency on Apple Silicon" width="100%">
</p>

---

## Primary-Source Federal Microdata & Pinned Provenance

Zero synthetic or mock data. Every empirical estimate traces directly to the pinned federal public-use microdata file verified read-only via `scripts/fetch_data.py --verify` and `data/manifest.json`:

- **Source:** AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Public Use File (`HC-256`)
  - Official URL: `https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip` (member `h256.dta`)
- **Explicit Sample Construction & Codebook Cleaning (`scripts/fetch_data.py`):**
  1. `19,140` raw persons in `h256.dta`
  2. Drop `457` zero-weight rows (`PERWT24F <= 0`) → `18,683` positive-weight persons (all ages)
  3. Restrict to civilian non-institutionalized adults (`AGELAST >= 18`) because MEPS adult priority chronic condition flags (`HIBPDX`, `CHDDX`) are coded `-1` (*Inapplicable*) for ages `< 18` → `15,126` positive-weight adults
  4. Resolve perceived health across panels (`RTHLTH53` → `RTHLTH42` → `RTHLTH31`) and drop `155` adults with AHRQ codebook missingness codes (`-1` Inapplicable, `-7` Refused, `-8` Don't Know, `-15` Cannot Be Computed) across health status or chronic conditions → **`14,971` analysis adults** representing **263.94 million** U.S. adults
- **Complex Survey Design Structure:** **`105` variance strata (`VARSTR`)**, **`264` Primary Sampling Units (`VARPSU`)**, **zero singleton strata** (`2` to `5` PSUs per stratum). Survey-weighted positive annual spending rate (`TOTEXP24 > 0`): **`85.45%`** (`13,085` positive / `1,886` zero), unconditional weighted mean **`$9,691.43`**, conditional weighted mean **`$11,341.37`**.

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
   Solved by damped Newton–Raphson IRLS with overflow-safe log-likelihood $\ell_1(\boldsymbol{\beta}_1) = \sum_i \tilde{w}_i [d_i \eta_{1i} - \max(\eta_{1i}, 0) - \ln(1 + e^{-|\eta_{1i}|})]$ fusing `p` and `ll` into a single hoisted NEON `exp_2d` + `_ln_2d` + `bsl.16b` pass, 4-column-blocked 2×-unrolled `fmla.2d` Fisher matrix assembly, and exact Cholesky (`L L^T`) solve (`9` iterations to `‖Δβ‖∞ < 1e-12`).
2. **Part 2 — Intensive Margin (Survey-Weighted Gamma GLM with Log Link on $Y > 0$):**
   $$\mu(\mathbf{x}_i) = \mathbb{E}[Y_i \mid Y_i > 0, \mathbf{x}_i] = \exp(\mathbf{x}_i^\top \boldsymbol{\beta}_2)$$
   Exploits two structural properties of Gamma-Log IRLS: (i) the Fisher scoring matrix $\mathbf{H}_2 = \mathbf{X}_+^\top \operatorname{diag}(\tilde{\mathbf{w}}_+) \mathbf{X}_+$ is **invariant across IRLS iterations**, so it is assembled and Cholesky-factored **only once per fit**, and (ii) using $y_i / \mu_i = y_i \exp(-\eta_{2i})$ eliminates every FP64 division (`fdiv.2d`) from the deviance and score residual pass (`16` iterations, exact Gamma deviance $D_2 = 28{,}266.464$, Pearson dispersion $\hat{\phi} = 5.110354$).
3. **Model Specification Diagnostics (Full Sample):**
   - **Manning–Mullahy (2001) Modified Park Test:** Weighted OLS of $\ln\!\big((y_i - \hat{\mu}_i)^2\big)$ on $[1, \ln(\hat{\mu}_i)]$ over $Y_i > 0$ via NEON `_ln_2d` ($\lambda = 0$ Gaussian, $\lambda = 1$ Poisson, $\lambda = 2$ Gamma, $\lambda = 3$ Inverse Gaussian).
   - **Pregibon (1980) Link Test:** Refits a 3-parameter survey-weighted Gamma-Log GLM of $Y_i$ on $[1, \hat{\eta}_{2i}, \hat{\eta}_{2i}^2]$ using the exact same `_fit_gamma_log_irls` kernel, extracting $\hat{\gamma}_2$, its Pearson-scaled SE, and $z$-statistic.
4. **Combined Unconditional Predictions & Average Marginal Effects (AMEs):**
   $$\hat{\mathbb{E}}[Y_i \mid \mathbf{x}_i] = \hat{p}_i \hat{\mu}_i$$
   - **Continuous covariates (`age_10`, per +10 years):** $\text{AME}_k = \frac{1}{W} \sum_i w_i \big[\hat{p}_i(1-\hat{p}_i)\hat{\beta}_{1k}\hat{\mu}_i + \hat{p}_i\hat{\mu}_i\hat{\beta}_{2k}\big]$.
   - **Binary covariates (`0 → 1` discrete counterfactuals):** $\text{AME}_k = \frac{1}{W} \sum_i w_i \big[\Lambda(\eta_{1i}^{(1)})\exp(\eta_{2i}^{(1)}) - \Lambda(\eta_{1i}^{(0)})\exp(\eta_{2i}^{(0)})\big]$, evaluated with **zero extra `exp_2d` calls and only one `fdiv.2d` per pair** by scaling precomputed $q_i = e^{-\eta_{1i}}$ and $\mu_i = e^{\eta_{2i}}$ via branchless `fcmgt.2d` + `bsl.16b`.
5. **Complex-Survey Stratified-Cluster Rao–Wu PSU Resampling (`B = 500`, `SplitMix64`):**
   For each stratum $h \in \{1, \dots, 105\}$ with $n_h \in [2, 5]$ PSUs, draws $m_h = n_h - 1$ PSUs with replacement (`seed = 20261224`), rescaling weights by $w_i^{(b)} = \tilde{w}_i \frac{n_h}{n_h - 1} m_{h,c}^*$ (strictly non-negative, exact stratified linearization variance equivalence). Compacts active PSUs via 32-byte `ldp q / stp q`, warm-starts Part 1 and Part 2 IRLS from the full-sample MLE, refits all `B = 500` full two-part models + AMEs, and computes exact `ddof = 1` SEs and linear-interpolated 95% CIs via in-place heapsort.

---

## Empirical Findings — AHRQ MEPS 2024 (`N = 14,971` Adults, `B = 500` Rao–Wu PSU)

All numbers below are taken verbatim from `data/benchmark_results.json` (reference categories: Male, Any Private Insurance `INSCOV24=1`, Middle/High Income `>=200% FPL`, Excellent/Very Good Perceived Health):

| Covariate | Part 1 Logit $\hat{\beta}_1$ (`SE`) | Part 2 Gamma-Log $\hat{\beta}_2$ (`SE`) | Combined Unconditional AME (USD/yr) | Rao–Wu SE | 95% Rao–Wu CI (USD/yr) |
| :--- | :---: | :---: | ---: | ---: | :---: |
| **Predicted Mean $\hat{\mathbb{E}}[Y]$** | `0.4824` (`0.1203`) | `7.8680` (`0.0775`) | **`$9,886.86`** | `$262.35` | `[$9,421.38, $10,472.82]` |
| **Age (+10 yrs, cont.)** | `+0.2399` (`0.0244`) | `+0.1614` (`0.0140`) | **`+$1,756.00`** | `$138.71` | `[+$1,476.19, +$2,027.77]` |
| **Female (vs. Male)** | `+0.7157` (`0.0698`) | `+0.2778` (`0.0407`) | **`+$3,198.96`** | `$411.23` | `[+$2,417.38, +$3,998.72]` |
| **Public Ins. (vs. Private)** | `-0.4397` (`0.1083`) | `-0.2025` (`0.0599`) | **`-$2,244.57`** | `$579.16` | `[-$3,318.09, -$1,120.11]` |
| **Uninsured (vs. Private)** | `-2.0806` (`0.0954`) | `-1.1538` (`0.1180`) | **`-$7,924.64`** | `$393.68` | `[-$8,722.75, -$7,155.50]` |
| **Poor/Near-Poor (`<125%` FPL)** | `-0.2961` (`0.1017`) | `-0.0104` (`0.0840`) | **`-$313.96`** | `$804.25` | `[-$1,998.38, +$1,233.84]` |
| **Low Income (`125–199%` FPL)** | `-0.4896` (`0.1173`) | `-0.2218` (`0.0642`) | **`-$2,332.05`** | `$537.15` | `[-$3,355.00, -$1,207.91]` |
| **Good Health (vs. Exc/VG)** | `+0.0941` (`0.0762`) | `+0.4420` (`0.0562`) | **`+$4,929.75`** | `$718.53` | `[+$3,519.50, +$6,341.34]` |
| **Fair/Poor Health (vs. Exc/VG)** | `+0.7855` (`0.1324`) | `+1.0928` (`0.0631`) | **`+$16,228.84`** | `$1,479.12` | `[+$13,515.21, +$19,181.15]` |
| **Diabetes (`DIABDX_M18`)** | `+0.7101` (`0.1650`) | `+0.2932` (`0.0534`) | **`+$3,637.08`** | `$620.95` | `[+$2,540.39, +$4,892.70]` |
| **Hypertension (`HIBPDX`)** | `+0.9807` (`0.1108`) | `+0.1576` (`0.0495`) | **`+$2,178.47`** | `$507.46` | `[+$1,265.73, +$3,203.73]` |
| **Coronary Heart Dis. (`CHDDX`)** | `+1.0224` (`0.3282`) | `+0.3802` (`0.0594`) | **`+$5,078.54`** | `$827.12` | `[+$3,601.64, +$6,807.25]` |

### Specification Diagnostics (Verbatim)
- **Part 1 Log-Likelihood ($\ell_1$, normalized weights):** `-5,044.076192` (`9` IRLS iterations)
- **Part 2 Gamma Deviance ($D_2$) & Pearson Dispersion ($\hat{\phi}$):** `28,266.464485`, $\hat{\phi} = 5.110354$ (`16` IRLS iterations)
- **Manning–Mullahy Modified Park Test:** $\hat{\alpha} = 0.807662$, **$\hat{\lambda} = 1.817488$** (`SE = 0.025506`) — cleanly supporting the Gamma variance function ($\lambda = 2$, $V(\mu) \propto \mu^2$) over Gaussian ($\lambda = 0$), Poisson ($\lambda = 1$), or Inverse Gaussian ($\lambda = 3$).
- **Pregibon Link Test (`Gamma-Log` on $[1, \hat{\eta}_2, \hat{\eta}_2^2]$):** $\hat{\gamma}_0 = -4.955640$, $\hat{\gamma}_1 = +2.090120$, **$\hat{\gamma}_2 = -0.059641$** (`SE = 0.030296`, **$z = -1.9686$**; `21` IRLS iterations) — borderline at $\alpha = 0.05$, reported verbatim and discussed in **Scope, Limitations & Where We Lose** below.

---

## Interleaved Compute-Only Benchmarks & Parity Verification

Strictly **equal-rep interleaved** timing after warmup (`reps = 5` for `B = 0`, `reps = 3` for `B = 500`; file `open`/`mmap`, finiteness/domain validation, and workspace allocations strictly **outside** the `CNTVCT_EL0` timer; C baselines compiled with `Apple clang 21.0.0 -Wall -Wextra -Werror` on macOS 27.3.1, `arm64`). Every number is sourced directly from `data/benchmark_results.json`:

| Workload (`N = 14,971`, `P = 12`) | Raw ARM64 NEON (`32.4 KiB`, `0 libc`) | NEON-C Intrinsics (`<arm_neon.h>`, `-O3`) | Scalar C (`-O3 -fno-tree-vectorize`) | Python `statsmodels` + NumPy | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Point + Park + Pregibon + AMEs (`B = 0`)** | **`4.79 ms`** | `5.32 ms` | `20.15 ms` | `140.95 ms` | **`1.11×`** | **`4.21×`** | **`29.42×`** |
| **Rao–Wu PSU Bootstrap (`B = 500`, `105` strata / `264` PSUs)** | **`859.27 ms`** (`582 /s`) | **`783.97 ms`** (`638 /s`) | `3,303.48 ms` (`151 /s`) | `2,256.19 ms` (`222 /s`) | `0.91×` | **`3.85×`** | **`2.63×`** |

### Class-A Numerical Parity & Direct `--test-math` Accuracy (`data/benchmark_results.json`)

| Verification Suite | Core Point (`β1, β2, AME`) | Diagnostics (`ll1, D2, φ̂, Park, Link`) | `B = 500` Rao–Wu SEs & 95% CIs | Overall Max Rel | Class |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ARM64 vs. NEON-C** | `1.61e-14` | `6.70e-13` | `1.44e-14` | `6.70e-13` | **Class A** |
| **ARM64 vs. Scalar-C** | `1.94e-14` | `6.93e-12` | `1.15e-14` | `6.93e-12` | **Class A** |
| **ARM64 vs. Python `statsmodels` Oracle** | `4.46e-13` | `2.39e-12` | `4.24e-12` | `4.24e-12` | **Class A** |

- **Direct `--test-math` (`M = 4,000` points via `dist/twopm_arm64 --test-math`):**
  - `exp_2d` over `[-700, 700]`: **`3.14e-16`** max relative error (**bit-exact `0.0`** vs NEON-C)
  - `ln_2d` over `[1e-300, 1e+300]`: **`3.82e-16`** max relative error (**bit-exact `0.0`** vs NEON-C)

---

## Verified Raw ARM64+NEON Machine Code (`otool -tvj dist/twopm_arm64`)

Selected live instructions from `dist/twopm_arm64` (`33,144 B`, `3,148` instructions, `327` NEON `.2d` opcodes, SHA-256 `c4593f30db999ab7...`):

| Address | Machine Word | Disassembly | Role |
| :--- | :--- | :--- | :--- |
| `0x100001020` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| `0x1000017ac` | `d53be009` | `mrs x9, CNTFRQ_EL0` | Live hardware timer frequency (`24,000,000 Hz`) |
| `0x1000017b8` | `d53be049` | `mrs x9, CNTVCT_EL0` | Compute-only virtual cycle counter |
| `0x10000189c` | `6eeae4e8` | `fcmgt.2d v8, v7, v10` | Branchless `y > 0` mask for NEON `ln_2d` |
| `0x100001aa4` | `4e60cc85` | `fmla.2d v5, v4, v0` | Hoisted degree-12 Horner `exp_2d` polynomial |
| `0x100001b04` | `4f745463` | `shl.2d v3, v3, #0x34` | IEEE-754 FP64 $2^k$ exponent reconstruction |
| `0x100002b2c` | `4f4c0464` | `sshr.2d v4, v3, #0x34` | Branch-free `ln_2d` signed exponent extraction |
| `0x100002ba0` | `4e61d884` | `scvtf.2d v4, v4` | Convert 2× int64 exponent $k \to$ FP64 |
| `0x1000033a8` | `4ee0f8e0` | `fabs.2d v0, v7` | Overflow-safe Logit `|η|` range check & softplus |
| `0x100003448` | `6e6ae4e9` | `fcmge.2d v9, v7, v10` | Branchless `η >= 0` probability selection |
| `0x100003ec4` | `6e711e06` | `bsl.16b v6, v16, v17` | Single-division counterfactual binary AME select |

### Safety & Binary Hygiene Guarantees
- **Zero `libc`/`libm`:** `nm -u dist/twopm_arm64` returns `no symbols` (`rc = 0`); valid ad-hoc `codesign -vvv`.
- **Zero-TOCTOU Output Aliasing Guard:** Opens the output file with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), runs `fstat64(out_fd)` on the **opened fd**, compares `(st_dev, st_ino)` against input `(in_dev, in_ino)`, and aborts with exit `4` **before** `ftruncate(out_fd, 0)` if they match — eliminating both direct-path and symlink/hardlink TOCTOU truncation races.
- **Live `CNTFRQ_EL0` Accounting:** `dist/twopm_arm64` (`LC_BUILD_VERSION` macOS 14.0) reads `24,000,000 Hz`, while Apple clang 21 binaries read `1,000,000,000 Hz`; all binaries write their live `CNTFRQ_EL0` into the output header and convert ticks to nanoseconds with overflow-safe `(ticks // freq) * 1e9 + ((ticks % freq) * 1e9) / freq`.
- **Deterministic Exit Codes (`1`–`8`), verified identically across ARM64, NEON-C, and Scalar-C:** `1` invalid CLI arguments, `2` input open/fstat/lseek/mmap/short-file error, `3` corrupt header/bounds/overflow/size/stratum/PSU partition/invalid `B=1` or `bin_mask`, `4` output open error or input==output `(st_dev, st_ino)` alias before `ftruncate`, `5` ftruncate/write error, `6` mmap allocation failure, `7` non-finite (`NaN` or `±Inf` via `0x7FF` exponent mask) or domain violation (`y < 0`, `w <= 0`, zero positive spending, all positive spending, non-binary `{0,1}` value in binary column), `8` singular Fisher matrix, complete separation (`‖β‖∞ > 40`), or IRLS non-convergence.

---

## Scope, Limitations & Where We Lose

1. **Associational Cross-Sectional Estimates, Not Causal Insurance Effects:** The MEPS 2024 estimates (`ins_uninsured = -$7,925`, `ins_public = -$2,245`) are descriptive covariate-adjusted cross-sectional associations, **not** causal treatment effects of health insurance coverage. Insurance status reflects adverse selection, employment sorting, Medicaid eligibility triggered by health or income shocks, and unmeasured care-seeking preferences; causal identification requires randomized or quasi-experimental variation (e.g., OHIE, RAND HIE, or Medicaid expansion DiD).
2. **Specification Diagnostics Reported Verbatim (Park & Pregibon):** The Modified Park slope $\hat{\lambda} = 1.817 \pm 0.026$ sits slightly below the exact Gamma value of `2.0` (consistent with heavy-tailed medical spending where variance scales slightly below $\mu^2$), and the Pregibon Link Test yields $\hat{\gamma}_2 = -0.0596$ (`z = -1.969`, borderline at 5%). This flags mild functional-form curvature in the linear index (e.g., nonlinear age profiles or age $\times$ chronic-condition interactions) that a richer specification or generalized gamma / Box–Cox link model could absorb; we intentionally retain the canonical parsimonious 12-covariate Logit + Gamma-Log specification and report the diagnostic verbatim rather than p-hacking covariates.
3. **Civilian Non-Institutionalized Adult Scope (`18+`):** MEPS `HC-256` covers the U.S. civilian non-institutionalized population and excludes nursing-home residents, incarcerated individuals, and active-duty military. Restricting to `AGELAST >= 18` (`N = 14,971`) ensures complete adult chronic condition reporting (`HIBPDX`, `CHDDX`), so estimates do not generalize to pediatric spending.
4. **Honest NEON-C Comparison (Where We Lose):** On full-sample point estimation + diagnostics (`B = 0`), our `32.4 KiB` raw ARM64+NEON binary **beats `-O3` NEON-C (`4.79 ms` vs `5.32 ms`, `1.11×`)**, beats Scalar-C by `4.21×`, and beats Python `statsmodels` by `29.42×`. On the `B = 500` Rao–Wu bootstrap, however, clang `-O3` NEON-C edges out our raw binary (`784.0 ms` vs `859.3 ms`, `0.91×`) for two concrete reasons: (a) clang inlines `neon_ln_2d` directly inside `eval_logit_ll_and_p` and hoists its 14 rodata constants out of the `N`-loop, whereas our binary keeps `_ln_2d` as an out-of-line `bl _ln_2d` subroutine to stay compact (`32.4 KiB`), and (b) NEON-C invokes libc's 64-byte SIMD `memcpy` during PSU row compaction while our binary uses a 32-byte `ldp q / stp q` loop. Both remain **3.85×–4.21× faster than Scalar-C** and **2.63×–29.42× faster than Python**.
5. **Hardware & OS Portability:** `dist/twopm_arm64` targets macOS Apple Silicon (`arm64` XNU Mach-O) only; `baselines/c/twopm_c.c` guards `CNTVCT_EL0` with `#if defined(__aarch64__)` and falls back cleanly to `CLOCK_MONOTONIC` on non-ARM64 platforms.

---

## Reproducibility & Local Verification

All verification runs **100% locally ($0 CI spend, zero `.github/workflows`)**:

```bash
# 1. Verify pinned MEPS 2024 HC-256 dataset & manifest (read-only default)
python3 scripts/fetch_data.py --verify

# 2. Run the full 6-gate local verification suite (manifest, Mach-O hygiene,
#    C baseline builds, pytest parity/exit-codes/aliasing, benchmark receipts & ruff)
bash scripts/verify.sh

# 3. Re-run interleaved benchmarks & regenerate assets/twopm_benchmark.png
.venv/bin/python scripts/benchmark_and_plot.py
.venv/bin/python scripts/render_header.py
```
