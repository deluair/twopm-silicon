/*
 * twopm_c.c — Matched Scalar-C baseline for twopm-silicon
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror
 *
 * Implements the exact Two-Part Medical Expenditure Model with zero artificial handicaps:
 *   Part 1: Survey-weighted Logistic Regression (damped Newton-Raphson IRLS, fused ll+p pass)
 *   Part 2: Survey-weighted Gamma GLM with Log Link (constant Fisher matrix, single Cholesky)
 *   Diagnostics: Manning-Mullahy (2001) Modified Park Test (cached log residuals) + Pregibon (1980) Link Test
 *   AMEs: Precomputed (q, mu, ey) continuous, standalone binary 0->1, and mutually exclusive categorical contrasts
 *   Uncertainty: Stratified-Cluster Rao-Wu PSU Resampling (B replicates, SplitMix64) on beta1, beta2, AMEs, Park, Link
 *
 * Security & numerical hardening:
 *   - Bounded private anonymous RAM input snapshot (read() loop into MAP_PRIVATE | MAP_ANON)
 *   - Zero-TOCTOU output aliasing guard (fstat on opened fd before ftruncate) + checked close()
 *   - Positive dispersion & denominator guards + full post-compute IEEE-754 0x7FF output finiteness sweep
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_IN      0x32304E494D505754ULL /* "TWPMIN02" */
#define MAGIC_OUT     0x3230544F4D505754ULL /* "TWPMOT02" */
#define MAGIC_MATH_IN 0x3148544D4D505754ULL /* "TWPMMTH1" */
#define MAGIC_MATH_OT 0x314F544D4D505754ULL /* "TWPMMTO1" */

#define P_MAX 32
#define N_MAX 500000ULL
#define H_MAX 10000ULL
#define G_MAX 50000ULL
#define B_MAX 5000ULL
#define MAX_INPUT_BYTES (256ULL * 1024ULL * 1024ULL)

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int open_and_read_private(const char *path, size_t min_size,
                                 const uint8_t **out_ptr, size_t *out_sz,
                                 dev_t *out_dev, ino_t *out_ino) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return 2;
    }
    if (st.st_size < (off_t)min_size) {
        close(fd);
        return 2;
    }
    if ((uint64_t)st.st_size > MAX_INPUT_BYTES) {
        close(fd);
        return 6;
    }
    size_t sz = (size_t)st.st_size;
    size_t alloc_sz = (sz + 16383U) & ~16383U;
    void *p = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return 6;
    }
    uint8_t *cur = (uint8_t *)p;
    size_t rem = sz;
    while (rem > 0) {
        ssize_t r = read(fd, cur, rem);
        if (r <= 0) {
            munmap(p, alloc_sz);
            close(fd);
            return 2;
        }
        cur += (size_t)r;
        rem -= (size_t)r;
    }
    close(fd);
    *out_ptr = (const uint8_t *)p;
    *out_sz = sz;
    *out_dev = st.st_dev;
    *out_ino = st.st_ino;
    return 0;
}

static int write_file_no_alias(const char *out_path, const void *buf, size_t len,
                               dev_t in_dev, ino_t in_ino) {
    int fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) return 4;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return 5;
    }
    if (st.st_dev == in_dev && st.st_ino == in_ino) {
        close(fd);
        return 4;
    }
    if (ftruncate(fd, 0) != 0) {
        close(fd);
        return 5;
    }
    const uint8_t *cur = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(fd, cur, rem);
        if (w <= 0) {
            close(fd);
            return 5;
        }
        cur += (size_t)w;
        rem -= (size_t)w;
    }
    if (close(fd) != 0) return 5;
    return 0;
}

static int cholesky_factor(const double *H, double *L, size_t P) {
    for (size_t i = 0; i < P * P; i++) L[i] = 0.0;
    for (size_t i = 0; i < P; i++) {
        for (size_t j = 0; j <= i; j++) {
            double s = H[i * P + j];
            for (size_t k = 0; k < j; k++) {
                s -= L[i * P + k] * L[j * P + k];
            }
            if (i == j) {
                if (!(s > 1e-14) || !is_finite_f64(s)) return 0;
                L[i * P + j] = sqrt(s);
            } else {
                L[i * P + j] = s / L[j * P + j];
            }
        }
    }
    return 1;
}

static void cholesky_solve(const double *L, const double *rhs, double *x, size_t P) {
    double tmp[P_MAX];
    for (size_t i = 0; i < P; i++) {
        double s = rhs[i];
        for (size_t k = 0; k < i; k++) s -= L[i * P + k] * tmp[k];
        tmp[i] = s / L[i * P + i];
    }
    for (size_t ii = P; ii > 0; ii--) {
        size_t i = ii - 1;
        double s = tmp[i];
        for (size_t k = i + 1; k < P; k++) s -= L[k * P + i] * x[k];
        x[i] = s / L[i * P + i];
    }
}

static void build_weighted_xtx(const double *X_col, const double *wt, double *vx_tmp,
                               size_t N_act, size_t stride, size_t P, double *H) {
    for (size_t a = 0; a < P; a++) {
        const double *xa = X_col + a * stride;
        for (size_t i = 0; i < N_act; i++) vx_tmp[i] = wt[i] * xa[i];
        for (size_t b = a; b < P; b++) {
            const double *xb = X_col + b * stride;
            double acc = 0.0;
            for (size_t i = 0; i < N_act; i++) {
                acc += vx_tmp[i] * xb[i];
            }
            H[a * P + b] = acc;
            H[b * P + a] = acc;
        }
    }
}

/* Fused Logit LL + p_buf evaluation: computes BOTH ll AND p in a single exp(-|eta|) pass */
static int eval_logit_ll_and_p(const double *X_col, const double *d, const double *w,
                               size_t N_act, size_t stride, size_t P, const double *beta,
                               double *eta_buf, double *p_buf, double *ll_out) {
    for (size_t i = 0; i < N_act; i++) eta_buf[i] = 0.0;
    for (size_t p = 0; p < P; p++) {
        const double *xp = X_col + p * stride;
        double bp = beta[p];
        for (size_t i = 0; i < N_act; i++) eta_buf[i] += bp * xp[i];
    }
    double ll = 0.0;
    for (size_t i = 0; i < N_act; i++) {
        double eta = eta_buf[i];
        if (!is_finite_f64(eta) || fabs(eta) > 300.0) return 0;
        double abs_e = fabs(eta);
        double e = exp(-abs_e);
        double denom = 1.0 + e;
        p_buf[i] = (eta >= 0.0 ? 1.0 : e) / denom;
        double max_e = eta > 0.0 ? eta : 0.0;
        double sp = max_e + log(denom);
        ll += w[i] * (d[i] * eta - sp);
    }
    if (!is_finite_f64(ll)) return 0;
    *ll_out = ll;
    return 1;
}

static int fit_logit_irls(const double *X_col, const double *d, const double *w,
                          size_t N_act, size_t stride, size_t P,
                          double *beta, double *eta_buf, double *v_buf, double *r_buf,
                          double *vx_tmp, double *ll_out, uint64_t *iters_out) {
    double cur_ll = 0.0;
    if (!eval_logit_ll_and_p(X_col, d, w, N_act, stride, P, beta, eta_buf, v_buf, &cur_ll)) return 0;

    double g[P_MAX], H[P_MAX * P_MAX], L[P_MAX * P_MAX], step[P_MAX], cand[P_MAX];
    for (uint64_t it = 1; it <= 40; it++) {
        for (size_t i = 0; i < N_act; i++) {
            double p = v_buf[i];
            r_buf[i] = w[i] * (d[i] - p);
            v_buf[i] = w[i] * p * (1.0 - p);
        }
        for (size_t p = 0; p < P; p++) {
            const double *xp = X_col + p * stride;
            double acc = 0.0;
            for (size_t i = 0; i < N_act; i++) acc += r_buf[i] * xp[i];
            g[p] = acc;
        }
        build_weighted_xtx(X_col, v_buf, vx_tmp, N_act, stride, P, H);
        if (!cholesky_factor(H, L, P)) return 0;
        cholesky_solve(L, g, step, P);

        double alpha = 1.0;
        int accepted = 0;
        double next_ll = 0.0;
        while (alpha >= (1.0 / 65536.0)) {
            for (size_t p = 0; p < P; p++) cand[p] = beta[p] + alpha * step[p];
            if (eval_logit_ll_and_p(X_col, d, w, N_act, stride, P, cand, eta_buf, v_buf, &next_ll)) {
                double tol_ll = 1e-11 * (1.0 + fabs(cur_ll));
                if (next_ll >= cur_ll - tol_ll) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) return 0;

        double max_step = 0.0;
        double max_beta = 0.0;
        for (size_t p = 0; p < P; p++) {
            beta[p] = cand[p];
            double ds = fabs(alpha * step[p]);
            if (ds > max_step) max_step = ds;
            double ab = fabs(beta[p]);
            if (ab > max_beta) max_beta = ab;
        }
        cur_ll = next_ll;
        if (max_beta > 40.0) return 0;
        if (max_step < 1e-12) {
            *ll_out = cur_ll;
            *iters_out = it;
            return 1;
        }
    }
    return 0;
}

/* Fused zero-division Gamma-Log deviance + score residual r_buf = w_pos * (y * exp(-eta) - 1) */
static int eval_gamma_dev_and_r(const double *X_col, const double *y, const double *ln_y,
                                const double *w_pos, size_t N_act, size_t stride, size_t P,
                                const double *beta, double *eta_buf, double *r_buf, double *dev_out) {
    for (size_t i = 0; i < N_act; i++) eta_buf[i] = 0.0;
    for (size_t p = 0; p < P; p++) {
        const double *xp = X_col + p * stride;
        double bp = beta[p];
        for (size_t i = 0; i < N_act; i++) eta_buf[i] += bp * xp[i];
    }
    double dev = 0.0;
    for (size_t i = 0; i < N_act; i++) {
        double eta = eta_buf[i];
        if (!is_finite_f64(eta) || fabs(eta) > 300.0) return 0;
        double inv_mu = exp(-eta);
        double wp = w_pos[i];
        double ym1 = y[i] * inv_mu - 1.0;
        r_buf[i] = wp * ym1;
        dev += wp * (ym1 - (ln_y[i] - eta));
    }
    dev *= 2.0;
    if (!is_finite_f64(dev)) return 0;
    *dev_out = dev;
    return 1;
}

static int fit_gamma_log_irls(const double *X_col, const double *y, const double *ln_y,
                              const double *w_pos, size_t N_act, size_t stride, size_t P,
                              double *beta, double *eta_buf, double *r_buf, double *vx_tmp,
                              double *L_out, double *dev_out, uint64_t *iters_out) {
    double H[P_MAX * P_MAX], L[P_MAX * P_MAX];
    build_weighted_xtx(X_col, w_pos, vx_tmp, N_act, stride, P, H);
    if (!cholesky_factor(H, L, P)) return 0;
    if (L_out != NULL) memcpy(L_out, L, P * P * sizeof(double));

    double cur_dev = 0.0;
    if (!eval_gamma_dev_and_r(X_col, y, ln_y, w_pos, N_act, stride, P, beta, eta_buf, r_buf, &cur_dev)) {
        return 0;
    }

    double g[P_MAX], step[P_MAX], cand[P_MAX];
    for (uint64_t it = 1; it <= 150; it++) {
        for (size_t p = 0; p < P; p++) {
            const double *xp = X_col + p * stride;
            double acc = 0.0;
            for (size_t i = 0; i < N_act; i++) acc += r_buf[i] * xp[i];
            g[p] = acc;
        }
        cholesky_solve(L, g, step, P);

        double alpha = 1.0;
        int accepted = 0;
        double next_dev = 0.0;
        while (alpha >= (1.0 / 65536.0)) {
            for (size_t p = 0; p < P; p++) cand[p] = beta[p] + alpha * step[p];
            if (eval_gamma_dev_and_r(X_col, y, ln_y, w_pos, N_act, stride, P, cand, eta_buf, r_buf, &next_dev)) {
                double tol_d = 1e-11 * (1.0 + fabs(cur_dev));
                if (next_dev <= cur_dev + tol_d) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) return 0;

        double max_step = 0.0;
        double max_beta = 0.0;
        for (size_t p = 0; p < P; p++) {
            beta[p] = cand[p];
            double ds = fabs(alpha * step[p]);
            if (ds > max_step) max_step = ds;
            double ab = fabs(beta[p]);
            if (ab > max_beta) max_beta = ab;
        }
        cur_dev = next_dev;
        if (max_beta > 40.0) return 0;
        if (max_step < 1e-12) {
            *dev_out = cur_dev;
            *iters_out = it;
            return 1;
        }
    }
    return 0;
}

static int compute_park(const double *w_pos, const double *y, const double *mu2,
                        const double *eta2, double *zy_buf, size_t N_act, int need_se,
                        double *alpha_out, double *lambda_out, double *se_out) {
    double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    size_t n_ok = 0;
    for (size_t i = 0; i < N_act; i++) {
        double wp = w_pos[i];
        if (wp > 0.0) {
            double diff = y[i] - mu2[i];
            double r2 = diff * diff;
            if (r2 > 0.0) {
                double zx = eta2[i];
                double zy = log(r2);
                zy_buf[i] = zy;
                sw += wp;
                sx += wp * zx;
                sy += wp * zy;
                sxx += wp * zx * zx;
                sxy += wp * zx * zy;
                n_ok++;
            } else {
                zy_buf[i] = 0.0;
            }
        } else {
            zy_buf[i] = 0.0;
        }
    }
    if (!(sw > 0.0)) return 0;
    double xbar = sx / sw;
    double ybar = sy / sw;
    double sxx_c = sxx - sw * xbar * xbar;
    double sxy_c = sxy - sw * xbar * ybar;
    if (!is_finite_f64(sxx_c) || !(sxx_c > 0.0)) return 0;
    double lam = sxy_c / sxx_c;
    double alp = ybar - lam * xbar;
    if (!is_finite_f64(lam) || !is_finite_f64(alp)) return 0;
    *alpha_out = alp;
    *lambda_out = lam;
    if (!need_se) {
        *se_out = 0.0;
        return 1;
    }
    if (n_ok < 3) return 0;
    double rss = 0.0;
    for (size_t i = 0; i < N_act; i++) {
        double wp = w_pos[i];
        if (wp > 0.0) {
            double diff = y[i] - mu2[i];
            if (diff * diff > 0.0) {
                double e = zy_buf[i] - (alp + lam * eta2[i]);
                rss += wp * e * e;
            }
        }
    }
    if (!is_finite_f64(rss) || rss < 0.0) return 0;
    double se = sqrt((rss / ((double)n_ok - 2.0)) / sxx_c);
    if (!is_finite_f64(se)) return 0;
    *se_out = se;
    return 1;
}

/* Fair cached-exponential AME kernel supporting continuous, standalone binary, and mutually exclusive categorical groups */
static void compute_ames(const double *X_col, const double *w, size_t N_act, size_t stride,
                         size_t P, uint64_t bin_mask, const uint8_t *cat_group,
                         const double *beta1, const double *beta2,
                         const double *eta1, const double *eta2,
                         double *q_buf, double *mu_buf, double *ey_buf,
                         double *ref_buf_3n, double *ame_out) {
    double w_tot = 0.0;
    double sum_ey = 0.0;
    for (size_t i = 0; i < N_act; i++) {
        double qi = exp(-eta1[i]);
        double mui = exp(eta2[i]);
        double eyi = mui / (1.0 + qi);
        q_buf[i] = qi;
        mu_buf[i] = mui;
        ey_buf[i] = eyi;
        w_tot += w[i];
        sum_ey += w[i] * eyi;
    }
    ame_out[0] = sum_ey / w_tot;

    uint64_t done_groups = 0;
    double *q_ref = ref_buf_3n;
    double *mu_ref = ref_buf_3n + stride;
    double *ey_ref = ref_buf_3n + 2 * stride;

    for (size_t k = 1; k < P; k++) {
        if (!((bin_mask >> k) & 1ULL)) {
            double b1k = beta1[k];
            double b2k = beta2[k];
            double acc = 0.0;
            for (size_t i = 0; i < N_act; i++) {
                double om_p = q_buf[i] / (1.0 + q_buf[i]);
                double me = ey_buf[i] * (b2k + om_p * b1k);
                acc += w[i] * me;
            }
            ame_out[k] = acc / w_tot;
            continue;
        }

        uint8_t g = cat_group[k];
        if (g == 0) {
            const double *xk = X_col + k * stride;
            double eb1_pos = exp(beta1[k]);
            double eb1_neg = exp(-beta1[k]);
            double eb2_pos = exp(beta2[k]);
            double eb2_neg = exp(-beta2[k]);
            double acc = 0.0;
            for (size_t i = 0; i < N_act; i++) {
                double qi = q_buf[i];
                double mui = mu_buf[i];
                double eyi = ey_buf[i];
                if (xk[i] > 0.5) {
                    double ey0 = (mui * eb2_neg) / (1.0 + qi * eb1_pos);
                    acc += w[i] * (eyi - ey0);
                } else {
                    double ey1 = (mui * eb2_pos) / (1.0 + qi * eb1_neg);
                    acc += w[i] * (ey1 - eyi);
                }
            }
            ame_out[k] = acc / w_tot;
        } else {
            if ((done_groups >> g) & 1ULL) continue;
            done_groups |= (1ULL << g);

            memcpy(q_ref, q_buf, N_act * sizeof(double));
            memcpy(mu_ref, mu_buf, N_act * sizeof(double));
            for (size_t j = k; j < P; j++) {
                if (cat_group[j] != g) continue;
                const double *xj = X_col + j * stride;
                double eb1_pos = exp(beta1[j]);
                double eb2_neg = exp(-beta2[j]);
                for (size_t i = 0; i < N_act; i++) {
                    if (xj[i] > 0.5) {
                        q_ref[i] *= eb1_pos;
                        mu_ref[i] *= eb2_neg;
                    }
                }
            }
            for (size_t i = 0; i < N_act; i++) {
                ey_ref[i] = mu_ref[i] / (1.0 + q_ref[i]);
            }
            for (size_t j = k; j < P; j++) {
                if (cat_group[j] != g) continue;
                double eb1_neg = exp(-beta1[j]);
                double eb2_pos = exp(beta2[j]);
                double acc = 0.0;
                for (size_t i = 0; i < N_act; i++) {
                    double ey_j = (mu_ref[i] * eb2_pos) / (1.0 + q_ref[i] * eb1_neg);
                    acc += w[i] * (ey_j - ey_ref[i]);
                }
                ame_out[j] = acc / w_tot;
            }
        }
    }
}

static void heapsort_f64(double *a, size_t n) {
    if (n < 2) return;
    for (size_t start = n / 2; start > 0; start--) {
        size_t root = start - 1;
        for (;;) {
            size_t child = 2 * root + 1;
            if (child >= n) break;
            if (child + 1 < n && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t = a[root]; a[root] = a[child]; a[child] = t;
                root = child;
            } else {
                break;
            }
        }
    }
    for (size_t end = n - 1; end > 0; end--) {
        double t = a[end]; a[end] = a[0]; a[0] = t;
        size_t root = 0;
        for (;;) {
            size_t child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double s = a[root]; a[root] = a[child]; a[child] = s;
                root = child;
            } else {
                break;
            }
        }
    }
}

static void summarize_boot(double *col, size_t B, double *se_out, double *lo_out, double *hi_out) {
    double mean = 0.0;
    for (size_t i = 0; i < B; i++) mean += col[i];
    mean /= (double)B;
    double ss = 0.0;
    for (size_t i = 0; i < B; i++) {
        double d = col[i] - mean;
        ss += d * d;
    }
    *se_out = sqrt(ss / (double)(B - 1));
    heapsort_f64(col, B);
    double pos_lo = 0.025 * (double)(B - 1);
    double pos_hi = 0.975 * (double)(B - 1);
    size_t i_lo = (size_t)pos_lo;
    size_t i_hi = (size_t)pos_hi;
    double f_lo = pos_lo - (double)i_lo;
    double f_hi = pos_hi - (double)i_hi;
    *lo_out = col[i_lo] + f_lo * (col[i_lo + 1 < B ? i_lo + 1 : i_lo] - col[i_lo]);
    *hi_out = col[i_hi] + f_hi * (col[i_hi + 1 < B ? i_hi + 1 : i_hi] - col[i_hi]);
}

static int run_test_math(const char *in_path, const char *out_path) {
    const uint8_t *raw = NULL;
    size_t sz = 0;
    dev_t in_dev = 0;
    ino_t in_ino = 0;
    int rc = open_and_read_private(in_path, 16, &raw, &sz, &in_dev, &in_ino);
    if (rc != 0) return rc;
    uint64_t magic, M;
    memcpy(&magic, raw, 8);
    memcpy(&M, raw + 8, 8);
    if (magic != MAGIC_MATH_IN || M < 2 || M > 1000000ULL || (M & 1ULL) != 0) return 3;
    if (sz != 16 + M * 16) return 3;
    const double *e_in = (const double *)(raw + 16);
    const double *l_in = e_in + M;
    uint8_t *out = (uint8_t *)malloc(16 + M * 16);
    if (!out) return 6;
    uint64_t omagic = MAGIC_MATH_OT;
    memcpy(out, &omagic, 8);
    memcpy(out + 8, &M, 8);
    double *e_out = (double *)(out + 16);
    double *l_out = e_out + M;
    for (size_t i = 0; i < M; i++) {
        if (!is_finite_f64(e_in[i]) || !is_finite_f64(l_in[i]) || !(l_in[i] > 0.0)) {
            free(out);
            return 7;
        }
        double xe = e_in[i];
        if (xe < -700.0) xe = -700.0;
        if (xe > 700.0) xe = 700.0;
        e_out[i] = exp(xe);
        l_out[i] = log(l_in[i]);
        if (!is_finite_f64(e_out[i]) || !is_finite_f64(l_out[i])) {
            free(out);
            return 8;
        }
    }
    rc = write_file_no_alias(out_path, out, 16 + M * 16, in_dev, in_ino);
    free(out);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--test-math") == 0) {
        return run_test_math(argv[2], argv[3]);
    }
    if (argc != 3) return 1;

    const uint8_t *raw = NULL;
    size_t sz = 0;
    dev_t in_dev = 0;
    ino_t in_ino = 0;
    int rc = open_and_read_private(argv[1], 96, &raw, &sz, &in_dev, &in_ino);
    if (rc != 0) return rc;

    uint64_t hdr[8];
    memcpy(hdr, raw, 64);
    uint8_t cat_group[32];
    memcpy(cat_group, raw + 64, 32);
    uint64_t magic = hdr[0], N = hdr[1], P = hdr[2], H = hdr[3], G = hdr[4], B = hdr[5], seed = hdr[6], bin_mask = hdr[7];

    if (magic != MAGIC_IN) return 3;
    if (N < 4 || N > N_MAX || P < 2 || P > P_MAX || H < 1 || H > H_MAX || G < 2 || G > G_MAX) return 3;
    if (B == 1 || B > B_MAX) return 3;
    if ((bin_mask & 1ULL) != 0) return 3;
    if (P < 64 && (bin_mask >> P) != 0) return 3;
    for (size_t k = 0; k < 32; k++) {
        uint8_t g = cat_group[k];
        if (g > 31) return 3;
        if (g > 0) {
            if (k >= P || ((bin_mask >> k) & 1ULL) == 0) return 3;
        }
    }

    uint64_t meta_bytes = 96ULL + 8ULL * H + 8ULL * G;
    uint64_t pad_bytes = (16ULL - (meta_bytes & 15ULL)) & 15ULL;
    uint64_t data_off = meta_bytes + pad_bytes;
    uint64_t f64_count = (P + 2ULL) * N;
    if (f64_count / (P + 2ULL) != N) return 3;
    uint64_t expected_sz = data_off + f64_count * 8ULL;
    if (expected_sz < data_off || sz != (size_t)expected_sz) return 3;

    const uint32_t *s_start = (const uint32_t *)(raw + 96);
    const uint32_t *s_count = s_start + H;
    const uint32_t *p_start = s_count + H;
    const uint32_t *p_count = p_start + G;

    uint64_t g_cursor = 0;
    for (uint64_t h = 0; h < H; h++) {
        if ((uint64_t)s_start[h] != g_cursor || s_count[h] < 2) return 3;
        g_cursor += (uint64_t)s_count[h];
    }
    if (g_cursor != G) return 3;

    uint64_t n_cursor = 0;
    for (uint64_t g = 0; g < G; g++) {
        if ((uint64_t)p_start[g] != n_cursor || p_count[g] < 1) return 3;
        n_cursor += (uint64_t)p_count[g];
    }
    if (n_cursor != N) return 3;

    const double *y_in = (const double *)(raw + data_off);
    const double *w_in = y_in + N;
    const double *X_in = w_in + N;

    uint64_t n_pos = 0;
    for (size_t i = 0; i < N; i++) {
        if (!is_finite_f64(y_in[i]) || !is_finite_f64(w_in[i])) return 7;
        if (y_in[i] < 0.0 || !(w_in[i] > 0.0)) return 7;
        if (y_in[i] > 0.0) n_pos++;
    }
    if (n_pos <= P || n_pos == N) return 7;
    for (size_t p = 0; p < P; p++) {
        const double *xp = X_in + p * N;
        int is_bin = (int)((bin_mask >> p) & 1ULL);
        for (size_t i = 0; i < N; i++) {
            double v = xp[i];
            if (!is_finite_f64(v)) return 7;
            if (is_bin && v != 0.0 && v != 1.0) return 7;
        }
    }
    for (size_t i = 0; i < N; i++) {
        uint64_t seen = 0;
        for (size_t p = 1; p < P; p++) {
            uint8_t g = cat_group[p];
            if (g == 0) continue;
            if (X_in[p * N + i] != 0.0) {
                uint64_t bit = 1ULL << g;
                if (seen & bit) return 7;
                seen |= bit;
            }
        }
    }

    size_t N_pad = (size_t)((N + 1ULL) & ~1ULL);
    double *w_norm = (double *)calloc(N_pad, sizeof(double));
    double *w_pos = (double *)calloc(N_pad, sizeof(double));
    double *d_ind = (double *)calloc(N_pad, sizeof(double));
    double *ln_y = (double *)calloc(N_pad, sizeof(double));
    double *eta1 = (double *)calloc(N_pad, sizeof(double));
    double *eta2 = (double *)calloc(N_pad, sizeof(double));
    double *mu2 = (double *)calloc(N_pad, sizeof(double));
    double *v_buf = (double *)calloc(N_pad, sizeof(double));
    double *r_buf = (double *)calloc(N_pad, sizeof(double));
    double *vx_tmp = (double *)calloc(N_pad, sizeof(double));
    double *X_work = (double *)calloc(P * N_pad, sizeof(double));
    double *y_act = (double *)calloc(N_pad, sizeof(double));
    double *d_act = (double *)calloc(N_pad, sizeof(double));
    double *lny_act = (double *)calloc(N_pad, sizeof(double));
    double *w_act = (double *)calloc(N_pad, sizeof(double));
    double *wpos_act = (double *)calloc(N_pad, sizeof(double));
    double *X_act = (double *)calloc(P * N_pad, sizeof(double));
    double *link_X = (double *)calloc(3 * N_pad, sizeof(double));
    double *psu_mult = (double *)calloc(G, sizeof(double));
    double *boot_store = B >= 2 ? (double *)calloc((3 * P + 2) * B, sizeof(double)) : NULL;

    if (!w_norm || !w_pos || !d_ind || !ln_y || !eta1 || !eta2 || !mu2 || !v_buf || !r_buf ||
        !vx_tmp || !X_work || !y_act || !d_act || !lny_act || !w_act || !wpos_act || !X_act ||
        !link_X || !psu_mult || (B >= 2 && !boot_store)) {
        return 6;
    }

    for (size_t p = 0; p < P; p++) {
        memcpy(X_work + p * N_pad, X_in + p * N, N * sizeof(double));
    }

    uint64_t freq_hz = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* 1. Weight normalization & precompute d_ind, w_pos, ln_y */
    double w_sum_raw = 0.0;
    for (size_t i = 0; i < N; i++) w_sum_raw += w_in[i];
    double w_mean = w_sum_raw / (double)N;
    double inv_w_mean = 1.0 / w_mean;
    double w_tot = 0.0, w_pos_tot = 0.0, sum_wy = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wn = w_in[i] * inv_w_mean;
        w_norm[i] = wn;
        w_tot += wn;
        sum_wy += wn * y_in[i];
        if (y_in[i] > 0.0) {
            d_ind[i] = 1.0;
            w_pos[i] = wn;
            ln_y[i] = log(y_in[i]);
            w_pos_tot += wn;
        } else {
            d_ind[i] = 0.0;
            w_pos[i] = 0.0;
            ln_y[i] = 0.0;
        }
    }
    double obs_mean_y = sum_wy / w_tot;
    double obs_pos_rate = w_pos_tot / w_tot;
    double obs_pos_mean_y = sum_wy / w_pos_tot;

    /* 2. Part 1: Survey-weighted Logit IRLS */
    double beta1[P_MAX];
    memset(beta1, 0, sizeof(beta1));
    double ll1 = 0.0;
    uint64_t it1 = 0;
    if (!fit_logit_irls(X_work, d_ind, w_norm, N, N_pad, P, beta1, eta1, v_buf, r_buf, vx_tmp, &ll1, &it1)) {
        return 8;
    }

    /* 3. Part 2: Survey-weighted Gamma-Log IRLS */
    double beta2[P_MAX];
    memset(beta2, 0, sizeof(beta2));
    beta2[0] = log(obs_pos_mean_y);
    double dev2 = 0.0;
    uint64_t it2 = 0;
    if (!fit_gamma_log_irls(X_work, y_in, ln_y, w_pos, N, N_pad, P, beta2, eta2, r_buf, vx_tmp, NULL, &dev2, &it2)) {
        return 8;
    }

    /* Pearson dispersion phi_hat with positive denominator & dispersion guard */
    double pearson_chi2 = 0.0;
    for (size_t i = 0; i < N; i++) {
        mu2[i] = exp(eta2[i]);
        if (w_pos[i] > 0.0) {
            double r = (y_in[i] - mu2[i]) / mu2[i];
            pearson_chi2 += w_pos[i] * r * r;
        }
    }
    double phi_den = w_pos_tot - (double)P;
    if (!(phi_den > 0.0)) return 8;
    double phi_hat = pearson_chi2 / phi_den;
    if (!(phi_hat > 0.0) || !is_finite_f64(phi_hat)) return 8;

    /* 4. Manning-Mullahy (2001) Modified Park Test */
    double park_alpha = 0.0, park_lambda = 0.0, park_se = 0.0;
    if (!compute_park(w_pos, y_in, mu2, eta2, v_buf, N, 1, &park_alpha, &park_lambda, &park_se)) {
        return 8;
    }

    /* 5. Pregibon (1980) Link Test: Gamma-Log GLM of y on [1, eta2, eta2^2] */
    for (size_t i = 0; i < N; i++) {
        link_X[i] = 1.0;
        link_X[N_pad + i] = eta2[i];
        link_X[2 * N_pad + i] = eta2[i] * eta2[i];
    }
    double link_beta[3] = {0.0, 1.0, 0.0};
    double link_L[9];
    double link_dev = 0.0;
    uint64_t link_iters = 0;
    if (!fit_gamma_log_irls(link_X, y_in, ln_y, w_pos, N, N_pad, 3, link_beta, v_buf, r_buf,
                            vx_tmp, link_L, &link_dev, &link_iters)) {
        return 8;
    }
    double link_chi2 = 0.0;
    for (size_t i = 0; i < N; i++) {
        if (w_pos[i] > 0.0) {
            double mu_l = exp(v_buf[i]);
            double r = (y_in[i] - mu_l) / mu_l;
            link_chi2 += w_pos[i] * r * r;
        }
    }
    double link_phi_den = w_pos_tot - 3.0;
    if (!(link_phi_den > 0.0)) return 8;
    double link_phi = link_chi2 / link_phi_den;
    if (!(link_phi > 0.0) || !is_finite_f64(link_phi)) return 8;
    double e2_rhs[3] = {0.0, 0.0, 1.0};
    double e2_sol[3];
    cholesky_solve(link_L, e2_rhs, e2_sol, 3);
    double link_var2 = link_phi * e2_sol[2];
    if (!(link_var2 > 0.0) || !is_finite_f64(link_var2)) return 8;
    double link_b2_se = sqrt(link_var2);
    double link_b2_z = link_beta[2] / link_b2_se;

    /* 6. Combined Unconditional AMEs (recompute clean eta1/eta2) */
    for (size_t i = 0; i < N; i++) { eta1[i] = 0.0; eta2[i] = 0.0; }
    for (size_t p = 0; p < P; p++) {
        const double *xp = X_work + p * N_pad;
        double b1p = beta1[p], b2p = beta2[p];
        for (size_t i = 0; i < N; i++) {
            eta1[i] += b1p * xp[i];
            eta2[i] += b2p * xp[i];
        }
    }
    double ame[P_MAX];
    compute_ames(X_work, w_norm, N, N_pad, P, bin_mask, cat_group, beta1, beta2,
                 eta1, eta2, v_buf, mu2, r_buf, link_X, ame);
    double pred_mean_y = ame[0];

    /* 7. Stratified-Cluster Rao-Wu PSU Resampling (B replicates: beta1, beta2, AMEs, Park, Link) */
    double b1_se[P_MAX], b1_lo[P_MAX], b1_hi[P_MAX];
    double b2_se[P_MAX], b2_lo[P_MAX], b2_hi[P_MAX];
    double am_se[P_MAX], am_lo[P_MAX], am_hi[P_MAX];
    memset(b1_se, 0, sizeof(b1_se)); memset(b1_lo, 0, sizeof(b1_lo)); memset(b1_hi, 0, sizeof(b1_hi));
    memset(b2_se, 0, sizeof(b2_se)); memset(b2_lo, 0, sizeof(b2_lo)); memset(b2_hi, 0, sizeof(b2_hi));
    memset(am_se, 0, sizeof(am_se)); memset(am_lo, 0, sizeof(am_lo)); memset(am_hi, 0, sizeof(am_hi));
    double park_boot_se = 0.0, park_ci_lo = 0.0, park_ci_hi = 0.0;
    double link_boot_se = 0.0, link_ci_lo = 0.0, link_ci_hi = 0.0;

    if (B >= 2) {
        uint64_t rng_state = seed;
        for (size_t rep = 0; rep < B; rep++) {
            memset(psu_mult, 0, G * sizeof(double));
            for (size_t h = 0; h < H; h++) {
                uint32_t st = s_start[h];
                uint32_t cnt = s_count[h];
                double scale = (double)cnt / (double)(cnt - 1U);
                for (uint32_t draw = 0; draw < cnt - 1U; draw++) {
                    uint64_t rv = splitmix64_next(&rng_state);
                    psu_mult[st + (uint32_t)(rv % (uint64_t)cnt)] += scale;
                }
            }

            size_t n_act = 0;
            for (size_t g = 0; g < G; g++) {
                double mult = psu_mult[g];
                if (mult == 0.0) continue;
                size_t rs = (size_t)p_start[g];
                size_t rc_g = (size_t)p_count[g];
                for (size_t k = 0; k < rc_g; k++) {
                    size_t src = rs + k;
                    size_t dst = n_act + k;
                    double wa = w_norm[src] * mult;
                    y_act[dst] = y_in[src];
                    d_act[dst] = d_ind[src];
                    lny_act[dst] = ln_y[src];
                    w_act[dst] = wa;
                    wpos_act[dst] = y_in[src] > 0.0 ? wa : 0.0;
                }
                for (size_t p = 0; p < P; p++) {
                    memcpy(X_act + p * N_pad + n_act, X_work + p * N_pad + rs, rc_g * sizeof(double));
                }
                n_act += rc_g;
            }

            double rb1[P_MAX], rb2[P_MAX], rame[P_MAX];
            memcpy(rb1, beta1, P * sizeof(double));
            memcpy(rb2, beta2, P * sizeof(double));
            double r_ll = 0.0, r_dev = 0.0;
            uint64_t r_it1 = 0, r_it2 = 0;
            if (!fit_logit_irls(X_act, d_act, w_act, n_act, N_pad, P, rb1, eta1, v_buf, r_buf, vx_tmp, &r_ll, &r_it1)) {
                return 8;
            }
            if (!fit_gamma_log_irls(X_act, y_act, lny_act, wpos_act, n_act, N_pad, P, rb2, eta2, r_buf, vx_tmp, NULL, &r_dev, &r_it2)) {
                return 8;
            }
            compute_ames(X_act, w_act, n_act, N_pad, P, bin_mask, cat_group, rb1, rb2,
                         eta1, eta2, v_buf, mu2, r_buf, link_X, rame);

            /* Replicate Park slope (mu2 & eta2 are fresh!) */
            double r_pa = 0.0, r_plam = 0.0, r_pse = 0.0;
            if (!compute_park(wpos_act, y_act, mu2, eta2, v_buf, n_act, 0, &r_pa, &r_plam, &r_pse)) {
                return 8;
            }

            /* Replicate Pregibon link_b2 (warm-started from full link_beta) */
            for (size_t i = 0; i < n_act; i++) {
                link_X[i] = 1.0;
                link_X[N_pad + i] = eta2[i];
                link_X[2 * N_pad + i] = eta2[i] * eta2[i];
            }
            double rlink_b[3] = {link_beta[0], link_beta[1], link_beta[2]};
            double rlink_dev = 0.0;
            uint64_t rlink_it = 0;
            if (!fit_gamma_log_irls(link_X, y_act, lny_act, wpos_act, n_act, N_pad, 3, rlink_b,
                                    v_buf, r_buf, vx_tmp, NULL, &rlink_dev, &rlink_it)) {
                return 8;
            }

            for (size_t p = 0; p < P; p++) {
                boot_store[p * B + rep] = rb1[p];
                boot_store[(P + p) * B + rep] = rb2[p];
                boot_store[(2 * P + p) * B + rep] = rame[p];
            }
            boot_store[(3 * P) * B + rep] = r_plam;
            boot_store[(3 * P + 1) * B + rep] = rlink_b[2];
        }

        for (size_t p = 0; p < P; p++) {
            summarize_boot(boot_store + p * B, B, &b1_se[p], &b1_lo[p], &b1_hi[p]);
            summarize_boot(boot_store + (P + p) * B, B, &b2_se[p], &b2_lo[p], &b2_hi[p]);
            summarize_boot(boot_store + (2 * P + p) * B, B, &am_se[p], &am_lo[p], &am_hi[p]);
        }
        summarize_boot(boot_store + (3 * P) * B, B, &park_boot_se, &park_ci_lo, &park_ci_hi);
        summarize_boot(boot_store + (3 * P + 1) * B, B, &link_boot_se, &link_ci_lo, &link_ci_hi);
    }

    uint64_t t1 = read_cntvct();
    uint64_t compute_ticks = t1 - t0;

    /* Serialize TWPMOT02 output buffer */
    size_t out_bytes = 64 + 176 + 12 * P * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) return 6;
    uint64_t ohdr[8] = {
        MAGIC_OUT, N, P, B, freq_hz, compute_ticks,
        (it1 & 0xFFFFULL) | ((it2 & 0xFFFFULL) << 16) | ((link_iters & 0xFFFFULL) << 32),
        n_pos
    };
    memcpy(out_buf, ohdr, 64);
    double scalars[22] = {
        ll1, dev2, phi_hat,
        park_alpha, park_lambda, park_se,
        link_beta[0], link_beta[1], link_beta[2], link_b2_se, link_b2_z,
        obs_mean_y, pred_mean_y, obs_pos_rate, obs_pos_mean_y, w_mean,
        park_boot_se, park_ci_lo, park_ci_hi,
        link_boot_se, link_ci_lo, link_ci_hi
    };
    memcpy(out_buf + 64, scalars, 176);
    double *dst = (double *)(out_buf + 240);
    memcpy(dst + 0 * P, beta1, P * sizeof(double));
    memcpy(dst + 1 * P, beta2, P * sizeof(double));
    memcpy(dst + 2 * P, ame, P * sizeof(double));
    memcpy(dst + 3 * P, b1_se, P * sizeof(double));
    memcpy(dst + 4 * P, b1_lo, P * sizeof(double));
    memcpy(dst + 5 * P, b1_hi, P * sizeof(double));
    memcpy(dst + 6 * P, b2_se, P * sizeof(double));
    memcpy(dst + 7 * P, b2_lo, P * sizeof(double));
    memcpy(dst + 8 * P, b2_hi, P * sizeof(double));
    memcpy(dst + 9 * P, am_se, P * sizeof(double));
    memcpy(dst + 10 * P, am_lo, P * sizeof(double));
    memcpy(dst + 11 * P, am_hi, P * sizeof(double));

    /* Full post-compute IEEE-754 0x7FF finiteness guard before opening output */
    const double *all_out = (const double *)(out_buf + 64);
    size_t n_out_doubles = 22 + 12 * P;
    for (size_t i = 0; i < n_out_doubles; i++) {
        if (!is_finite_f64(all_out[i])) {
            free(out_buf);
            return 8;
        }
    }

    rc = write_file_no_alias(argv[2], out_buf, out_bytes, in_dev, in_ino);
    free(out_buf);
    return rc;
}
