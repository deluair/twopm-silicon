/*
 * twopm_c_simd.c — Matched Apple Silicon NEON-Intrinsics C baseline for twopm-silicon
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror (strict IEEE-754, no -ffast-math)
 *
 * Uses explicit 128-bit FP64 ARM NEON intrinsics (<arm_neon.h>), restrict pointers,
 * clean noinline O(N) kernel boundaries (preventing outer-IRLS register-pressure dup.2d spills),
 * and matched 2x-unrolled multi-accumulator loops for:
 *   - Branch-free Cody-Waite + degree-12 Horner exp_2d (clamped to [-700, 700])
 *   - Branch-free subnormal-safe (2^54 scaling) sqrt(1/2)-centered degree-19 odd-Taylor ln_2d
 *   - 4-column-blocked 2x-unrolled NEON fmla.2d weighted X^T W X, X*beta, and X^T*r
 *   - Vectorized Logit IRLS, Gamma-Log IRLS, vectorized Park/Pregibon diagnostics,
 *     mutually-exclusive categorical AMEs & Stratified-PSU Rao-Wu B=500 bootstrap
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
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

/* Branch-free 2xFP64 NEON exp(x) matching silicon/math_neon.py bit-for-bit */
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t clamp_lo = vdupq_n_f64(-700.0);
    const float64x2_t clamp_hi = vdupq_n_f64(700.0);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEFA3800ULL));
    const float64x2_t ln2_lo = vdupq_n_f64(5.497923018708371e-14);
    const int64x2_t bias1023 = vdupq_n_s64(1023);

    x = vmaxq_f64(x, clamp_lo);
    x = vminq_f64(x, clamp_hi);

    float64x2_t kf_raw = vmulq_f64(x, inv_ln2);
    float64x2_t kf = vrndnq_f64(kf_raw);
    int64x2_t ki = vcvtnq_s64_f64(kf_raw);
    float64x2_t r = vfmsq_f64(x, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    float64x2_t p = vdupq_n_f64(1.0 / 479001600.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);

    int64x2_t pow2_bits = vshlq_n_s64(vaddq_s64(ki, bias1023), 52);
    return vmulq_f64(p, vreinterpretq_f64_s64(pow2_bits));
}

/* Branch-free subnormal-safe 2xFP64 NEON ln(x) matching silicon/math_neon.py bit-for-bit */
static inline float64x2_t neon_ln_2d(float64x2_t x) {
    const float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const float64x2_t pow2_54 = vdupq_n_f64(18014398509481984.0);
    const int64x2_t sub_k = vdupq_n_s64(-54);
    const int64x2_t zero_i = vdupq_n_s64(0);
    const uint64x2_t magic = vdupq_n_u64(0x3FE6A09E667F3BCDULL);
    const uint64x2_t mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEFA3800ULL));
    const float64x2_t ln2_lo = vdupq_n_f64(5.497923018708371e-14);

    uint64x2_t is_sub = vcgtq_f64(dbl_min, x);
    x = vmulq_f64(x, vbslq_f64(is_sub, pow2_54, one));

    uint64x2_t u = vsubq_u64(vreinterpretq_u64_f64(x), magic);
    int64x2_t k = vaddq_s64(vshrq_n_s64(vreinterpretq_s64_u64(u), 52), vbslq_s64(is_sub, sub_k, zero_i));
    float64x2_t m = vreinterpretq_f64_u64(vaddq_u64(vandq_u64(u, mask), magic));

    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(z, z);

    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, w);
    p = vfmaq_f64(one, p, w);

    float64x2_t res = vmulq_f64(vaddq_f64(z, z), p);
    float64x2_t kf = vcvtq_f64_s64(k);
    res = vfmaq_f64(res, kf, ln2_lo);
    res = vfmaq_f64(res, kf, ln2_hi);
    return res;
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
            for (size_t k = 0; k < j; k++) s -= L[i * P + k] * L[j * P + k];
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

/* 4-column-blocked, 2x-unrolled NEON .2d X^T diag(wt) X */
static __attribute__((noinline)) void build_weighted_xtx_neon(
    const double *restrict X_col, const double *restrict wt, double *restrict vx_tmp,
    size_t N_even, size_t stride, size_t P, double *restrict H) {
    for (size_t a = 0; a < P; a++) {
        const double *xa = X_col + a * stride;
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            vst1q_f64(vx_tmp + i, vmulq_f64(vld1q_f64(wt + i), vld1q_f64(xa + i)));
            vst1q_f64(vx_tmp + i + 2, vmulq_f64(vld1q_f64(wt + i + 2), vld1q_f64(xa + i + 2)));
        }
        for (; i < N_even; i += 2) {
            vst1q_f64(vx_tmp + i, vmulq_f64(vld1q_f64(wt + i), vld1q_f64(xa + i)));
        }
        size_t b = a;
        for (; b + 4 <= P; b += 4) {
            const double *xb0 = X_col + (b + 0) * stride;
            const double *xb1 = X_col + (b + 1) * stride;
            const double *xb2 = X_col + (b + 2) * stride;
            const double *xb3 = X_col + (b + 3) * stride;
            float64x2_t s0a = vdupq_n_f64(0.0), s0b = vdupq_n_f64(0.0);
            float64x2_t s1a = vdupq_n_f64(0.0), s1b = vdupq_n_f64(0.0);
            float64x2_t s2a = vdupq_n_f64(0.0), s2b = vdupq_n_f64(0.0);
            float64x2_t s3a = vdupq_n_f64(0.0), s3b = vdupq_n_f64(0.0);
            size_t j = 0;
            for (; j + 4 <= N_even; j += 4) {
                float64x2_t vxa = vld1q_f64(vx_tmp + j);
                float64x2_t vxb = vld1q_f64(vx_tmp + j + 2);
                s0a = vfmaq_f64(s0a, vxa, vld1q_f64(xb0 + j));
                s1a = vfmaq_f64(s1a, vxa, vld1q_f64(xb1 + j));
                s2a = vfmaq_f64(s2a, vxa, vld1q_f64(xb2 + j));
                s3a = vfmaq_f64(s3a, vxa, vld1q_f64(xb3 + j));
                s0b = vfmaq_f64(s0b, vxb, vld1q_f64(xb0 + j + 2));
                s1b = vfmaq_f64(s1b, vxb, vld1q_f64(xb1 + j + 2));
                s2b = vfmaq_f64(s2b, vxb, vld1q_f64(xb2 + j + 2));
                s3b = vfmaq_f64(s3b, vxb, vld1q_f64(xb3 + j + 2));
            }
            for (; j < N_even; j += 2) {
                float64x2_t vx = vld1q_f64(vx_tmp + j);
                s0a = vfmaq_f64(s0a, vx, vld1q_f64(xb0 + j));
                s1a = vfmaq_f64(s1a, vx, vld1q_f64(xb1 + j));
                s2a = vfmaq_f64(s2a, vx, vld1q_f64(xb2 + j));
                s3a = vfmaq_f64(s3a, vx, vld1q_f64(xb3 + j));
            }
            double h0 = vaddvq_f64(vaddq_f64(s0a, s0b));
            double h1 = vaddvq_f64(vaddq_f64(s1a, s1b));
            double h2 = vaddvq_f64(vaddq_f64(s2a, s2b));
            double h3 = vaddvq_f64(vaddq_f64(s3a, s3b));
            H[a * P + b + 0] = H[(b + 0) * P + a] = h0;
            H[a * P + b + 1] = H[(b + 1) * P + a] = h1;
            H[a * P + b + 2] = H[(b + 2) * P + a] = h2;
            H[a * P + b + 3] = H[(b + 3) * P + a] = h3;
        }
        for (; b < P; b++) {
            const double *xb = X_col + b * stride;
            float64x2_t s0a = vdupq_n_f64(0.0), s0b = vdupq_n_f64(0.0);
            size_t j = 0;
            for (; j + 4 <= N_even; j += 4) {
                s0a = vfmaq_f64(s0a, vld1q_f64(vx_tmp + j), vld1q_f64(xb + j));
                s0b = vfmaq_f64(s0b, vld1q_f64(vx_tmp + j + 2), vld1q_f64(xb + j + 2));
            }
            for (; j < N_even; j += 2) {
                s0a = vfmaq_f64(s0a, vld1q_f64(vx_tmp + j), vld1q_f64(xb + j));
            }
            double h0 = vaddvq_f64(vaddq_f64(s0a, s0b));
            H[a * P + b] = H[b * P + a] = h0;
        }
    }
}

static __attribute__((noinline)) void compute_eta_neon(
    const double *restrict X_col, size_t N_even, size_t stride, size_t P,
    const double *restrict beta, double *restrict eta_buf) {
    size_t p = 0;
    if (P >= 4) {
        float64x2_t b0 = vdupq_n_f64(beta[0]), b1 = vdupq_n_f64(beta[1]);
        float64x2_t b2 = vdupq_n_f64(beta[2]), b3 = vdupq_n_f64(beta[3]);
        const double *x0 = X_col + 0 * stride, *x1 = X_col + 1 * stride;
        const double *x2 = X_col + 2 * stride, *x3 = X_col + 3 * stride;
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            float64x2_t e0 = vmulq_f64(b0, vld1q_f64(x0 + i));
            float64x2_t e1 = vmulq_f64(b0, vld1q_f64(x0 + i + 2));
            e0 = vfmaq_f64(e0, b1, vld1q_f64(x1 + i));
            e1 = vfmaq_f64(e1, b1, vld1q_f64(x1 + i + 2));
            e0 = vfmaq_f64(e0, b2, vld1q_f64(x2 + i));
            e1 = vfmaq_f64(e1, b2, vld1q_f64(x2 + i + 2));
            e0 = vfmaq_f64(e0, b3, vld1q_f64(x3 + i));
            e1 = vfmaq_f64(e1, b3, vld1q_f64(x3 + i + 2));
            vst1q_f64(eta_buf + i, e0);
            vst1q_f64(eta_buf + i + 2, e1);
        }
        for (; i < N_even; i += 2) {
            float64x2_t e = vmulq_f64(b0, vld1q_f64(x0 + i));
            e = vfmaq_f64(e, b1, vld1q_f64(x1 + i));
            e = vfmaq_f64(e, b2, vld1q_f64(x2 + i));
            e = vfmaq_f64(e, b3, vld1q_f64(x3 + i));
            vst1q_f64(eta_buf + i, e);
        }
        p = 4;
    } else {
        float64x2_t b0 = vdupq_n_f64(beta[0]);
        for (size_t i = 0; i < N_even; i += 2) {
            vst1q_f64(eta_buf + i, vmulq_f64(b0, vld1q_f64(X_col + i)));
        }
        p = 1;
    }
    for (; p + 4 <= P; p += 4) {
        float64x2_t b0 = vdupq_n_f64(beta[p + 0]), b1 = vdupq_n_f64(beta[p + 1]);
        float64x2_t b2 = vdupq_n_f64(beta[p + 2]), b3 = vdupq_n_f64(beta[p + 3]);
        const double *x0 = X_col + (p + 0) * stride, *x1 = X_col + (p + 1) * stride;
        const double *x2 = X_col + (p + 2) * stride, *x3 = X_col + (p + 3) * stride;
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            float64x2_t e0 = vld1q_f64(eta_buf + i);
            float64x2_t e1 = vld1q_f64(eta_buf + i + 2);
            e0 = vfmaq_f64(e0, b0, vld1q_f64(x0 + i));
            e1 = vfmaq_f64(e1, b0, vld1q_f64(x0 + i + 2));
            e0 = vfmaq_f64(e0, b1, vld1q_f64(x1 + i));
            e1 = vfmaq_f64(e1, b1, vld1q_f64(x1 + i + 2));
            e0 = vfmaq_f64(e0, b2, vld1q_f64(x2 + i));
            e1 = vfmaq_f64(e1, b2, vld1q_f64(x2 + i + 2));
            e0 = vfmaq_f64(e0, b3, vld1q_f64(x3 + i));
            e1 = vfmaq_f64(e1, b3, vld1q_f64(x3 + i + 2));
            vst1q_f64(eta_buf + i, e0);
            vst1q_f64(eta_buf + i + 2, e1);
        }
        for (; i < N_even; i += 2) {
            float64x2_t e = vld1q_f64(eta_buf + i);
            e = vfmaq_f64(e, b0, vld1q_f64(x0 + i));
            e = vfmaq_f64(e, b1, vld1q_f64(x1 + i));
            e = vfmaq_f64(e, b2, vld1q_f64(x2 + i));
            e = vfmaq_f64(e, b3, vld1q_f64(x3 + i));
            vst1q_f64(eta_buf + i, e);
        }
    }
    for (; p < P; p++) {
        float64x2_t bp = vdupq_n_f64(beta[p]);
        const double *xp = X_col + p * stride;
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            vst1q_f64(eta_buf + i, vfmaq_f64(vld1q_f64(eta_buf + i), bp, vld1q_f64(xp + i)));
            vst1q_f64(eta_buf + i + 2, vfmaq_f64(vld1q_f64(eta_buf + i + 2), bp, vld1q_f64(xp + i + 2)));
        }
        for (; i < N_even; i += 2) {
            vst1q_f64(eta_buf + i, vfmaq_f64(vld1q_f64(eta_buf + i), bp, vld1q_f64(xp + i)));
        }
    }
}

static __attribute__((noinline)) void compute_grad_neon(
    const double *restrict X_col, const double *restrict r_buf, size_t N_even,
    size_t stride, size_t P, double *restrict g) {
    size_t p = 0;
    for (; p + 4 <= P; p += 4) {
        const double *x0 = X_col + (p + 0) * stride, *x1 = X_col + (p + 1) * stride;
        const double *x2 = X_col + (p + 2) * stride, *x3 = X_col + (p + 3) * stride;
        float64x2_t s0a = vdupq_n_f64(0.0), s0b = vdupq_n_f64(0.0);
        float64x2_t s1a = vdupq_n_f64(0.0), s1b = vdupq_n_f64(0.0);
        float64x2_t s2a = vdupq_n_f64(0.0), s2b = vdupq_n_f64(0.0);
        float64x2_t s3a = vdupq_n_f64(0.0), s3b = vdupq_n_f64(0.0);
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            float64x2_t ra = vld1q_f64(r_buf + i);
            float64x2_t rb = vld1q_f64(r_buf + i + 2);
            s0a = vfmaq_f64(s0a, ra, vld1q_f64(x0 + i));
            s0b = vfmaq_f64(s0b, rb, vld1q_f64(x0 + i + 2));
            s1a = vfmaq_f64(s1a, ra, vld1q_f64(x1 + i));
            s1b = vfmaq_f64(s1b, rb, vld1q_f64(x1 + i + 2));
            s2a = vfmaq_f64(s2a, ra, vld1q_f64(x2 + i));
            s2b = vfmaq_f64(s2b, rb, vld1q_f64(x2 + i + 2));
            s3a = vfmaq_f64(s3a, ra, vld1q_f64(x3 + i));
            s3b = vfmaq_f64(s3b, rb, vld1q_f64(x3 + i + 2));
        }
        for (; i < N_even; i += 2) {
            float64x2_t ri = vld1q_f64(r_buf + i);
            s0a = vfmaq_f64(s0a, ri, vld1q_f64(x0 + i));
            s1a = vfmaq_f64(s1a, ri, vld1q_f64(x1 + i));
            s2a = vfmaq_f64(s2a, ri, vld1q_f64(x2 + i));
            s3a = vfmaq_f64(s3a, ri, vld1q_f64(x3 + i));
        }
        g[p + 0] = vaddvq_f64(vaddq_f64(s0a, s0b));
        g[p + 1] = vaddvq_f64(vaddq_f64(s1a, s1b));
        g[p + 2] = vaddvq_f64(vaddq_f64(s2a, s2b));
        g[p + 3] = vaddvq_f64(vaddq_f64(s3a, s3b));
    }
    for (; p < P; p++) {
        const double *xp = X_col + p * stride;
        float64x2_t s0a = vdupq_n_f64(0.0), s0b = vdupq_n_f64(0.0);
        size_t i = 0;
        for (; i + 4 <= N_even; i += 4) {
            s0a = vfmaq_f64(s0a, vld1q_f64(r_buf + i), vld1q_f64(xp + i));
            s0b = vfmaq_f64(s0b, vld1q_f64(r_buf + i + 2), vld1q_f64(xp + i + 2));
        }
        for (; i < N_even; i += 2) {
            s0a = vfmaq_f64(s0a, vld1q_f64(r_buf + i), vld1q_f64(xp + i));
        }
        g[p] = vaddvq_f64(vaddq_f64(s0a, s0b));
    }
}

static __attribute__((noinline)) int eval_logit_ll_and_p_neon(
    const double *restrict X_col, const double *restrict d, const double *restrict w,
    size_t N_even, size_t stride, size_t P, const double *restrict beta,
    double *restrict eta_buf, double *restrict p_buf, double *restrict ll_out) {
    compute_eta_neon(X_col, N_even, stride, P, beta, eta_buf);
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t lim = vdupq_n_f64(300.0);
    float64x2_t acc = zero;
    uint64x2_t bad = vdupq_n_u64(0);
    for (size_t i = 0; i < N_even; i += 2) {
        float64x2_t eta = vld1q_f64(eta_buf + i);
        float64x2_t a = vabsq_f64(eta);
        bad = vorrq_u64(bad, vcgtq_f64(a, lim));
        float64x2_t e = neon_exp_2d(vnegq_f64(a));
        float64x2_t denom = vaddq_f64(one, e);
        uint64x2_t ge0 = vcgeq_f64(eta, zero);
        float64x2_t num = vbslq_f64(ge0, one, e);
        vst1q_f64(p_buf + i, vdivq_f64(num, denom));

        float64x2_t m = vmaxq_f64(eta, zero);
        float64x2_t sp = vaddq_f64(m, neon_ln_2d(denom));
        float64x2_t term = vfmaq_f64(vnegq_f64(sp), vld1q_f64(d + i), eta);
        acc = vfmaq_f64(acc, vld1q_f64(w + i), term);
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0) return 0;
    double ll = vaddvq_f64(acc);
    if (!is_finite_f64(ll)) return 0;
    *ll_out = ll;
    return 1;
}

static int fit_logit_irls_neon(const double *restrict X_col, const double *restrict d,
                               const double *restrict w, size_t N_even, size_t stride, size_t P,
                               double *restrict beta, double *restrict eta_buf,
                               double *restrict v_buf, double *restrict r_buf,
                               double *restrict vx_tmp, double *restrict ll_out,
                               uint64_t *restrict iters_out) {
    double cur_ll = 0.0;
    if (!eval_logit_ll_and_p_neon(X_col, d, w, N_even, stride, P, beta, eta_buf, v_buf, &cur_ll)) return 0;

    const float64x2_t one = vdupq_n_f64(1.0);
    double g[P_MAX], H[P_MAX * P_MAX], L[P_MAX * P_MAX], step[P_MAX], cand[P_MAX];
    for (uint64_t it = 1; it <= 40; it++) {
        for (size_t i = 0; i < N_even; i += 2) {
            float64x2_t p = vld1q_f64(v_buf + i);
            float64x2_t wi = vld1q_f64(w + i);
            float64x2_t di = vld1q_f64(d + i);
            vst1q_f64(r_buf + i, vmulq_f64(wi, vsubq_f64(di, p)));
            vst1q_f64(v_buf + i, vmulq_f64(wi, vmulq_f64(p, vsubq_f64(one, p))));
        }
        compute_grad_neon(X_col, r_buf, N_even, stride, P, g);
        build_weighted_xtx_neon(X_col, v_buf, vx_tmp, N_even, stride, P, H);
        if (!cholesky_factor(H, L, P)) return 0;
        cholesky_solve(L, g, step, P);

        double alpha = 1.0;
        int accepted = 0;
        double next_ll = 0.0;
        while (alpha >= (1.0 / 65536.0)) {
            for (size_t p = 0; p < P; p++) cand[p] = beta[p] + alpha * step[p];
            if (eval_logit_ll_and_p_neon(X_col, d, w, N_even, stride, P, cand, eta_buf, v_buf, &next_ll)) {
                double tol_ll = 1e-11 * (1.0 + fabs(cur_ll));
                if (next_ll >= cur_ll - tol_ll) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) return 0;

        double max_step = 0.0, max_beta = 0.0;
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

static __attribute__((noinline)) int eval_gamma_dev_and_r_neon(
    const double *restrict X_col, const double *restrict y, const double *restrict ln_y,
    const double *restrict w_pos, size_t N_even, size_t stride, size_t P,
    const double *restrict beta, double *restrict eta_buf, double *restrict r_buf,
    double *restrict dev_out) {
    compute_eta_neon(X_col, N_even, stride, P, beta, eta_buf);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t lim = vdupq_n_f64(300.0);
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    uint64x2_t bad = vdupq_n_u64(0);
    size_t i = 0;
    for (; i + 4 <= N_even; i += 4) {
        float64x2_t eta0 = vld1q_f64(eta_buf + i);
        float64x2_t eta1 = vld1q_f64(eta_buf + i + 2);
        bad = vorrq_u64(bad, vcgtq_f64(vabsq_f64(eta0), lim));
        bad = vorrq_u64(bad, vcgtq_f64(vabsq_f64(eta1), lim));
        float64x2_t inv_mu0 = neon_exp_2d(vnegq_f64(eta0));
        float64x2_t inv_mu1 = neon_exp_2d(vnegq_f64(eta1));
        float64x2_t wp0 = vld1q_f64(w_pos + i);
        float64x2_t wp1 = vld1q_f64(w_pos + i + 2);
        float64x2_t ym1_0 = vsubq_f64(vmulq_f64(vld1q_f64(y + i), inv_mu0), one);
        float64x2_t ym1_1 = vsubq_f64(vmulq_f64(vld1q_f64(y + i + 2), inv_mu1), one);
        vst1q_f64(r_buf + i, vmulq_f64(wp0, ym1_0));
        vst1q_f64(r_buf + i + 2, vmulq_f64(wp1, ym1_1));
        acc0 = vfmaq_f64(acc0, wp0, vsubq_f64(ym1_0, vsubq_f64(vld1q_f64(ln_y + i), eta0)));
        acc1 = vfmaq_f64(acc1, wp1, vsubq_f64(ym1_1, vsubq_f64(vld1q_f64(ln_y + i + 2), eta1)));
    }
    for (; i < N_even; i += 2) {
        float64x2_t eta = vld1q_f64(eta_buf + i);
        bad = vorrq_u64(bad, vcgtq_f64(vabsq_f64(eta), lim));
        float64x2_t inv_mu = neon_exp_2d(vnegq_f64(eta));
        float64x2_t wp = vld1q_f64(w_pos + i);
        float64x2_t ym1 = vsubq_f64(vmulq_f64(vld1q_f64(y + i), inv_mu), one);
        vst1q_f64(r_buf + i, vmulq_f64(wp, ym1));
        acc0 = vfmaq_f64(acc0, wp, vsubq_f64(ym1, vsubq_f64(vld1q_f64(ln_y + i), eta)));
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0) return 0;
    double dev = 2.0 * vaddvq_f64(vaddq_f64(acc0, acc1));
    if (!is_finite_f64(dev)) return 0;
    *dev_out = dev;
    return 1;
}

static int fit_gamma_log_irls_neon(const double *restrict X_col, const double *restrict y,
                                   const double *restrict ln_y, const double *restrict w_pos,
                                   size_t N_even, size_t stride, size_t P, double *restrict beta,
                                   double *restrict eta_buf, double *restrict r_buf,
                                   double *restrict vx_tmp, double *restrict L_out,
                                   double *restrict dev_out, uint64_t *restrict iters_out) {
    double H[P_MAX * P_MAX], L[P_MAX * P_MAX];
    build_weighted_xtx_neon(X_col, w_pos, vx_tmp, N_even, stride, P, H);
    if (!cholesky_factor(H, L, P)) return 0;
    if (L_out != NULL) memcpy(L_out, L, P * P * sizeof(double));

    double cur_dev = 0.0;
    if (!eval_gamma_dev_and_r_neon(X_col, y, ln_y, w_pos, N_even, stride, P, beta, eta_buf, r_buf, &cur_dev)) {
        return 0;
    }

    double g[P_MAX], step[P_MAX], cand[P_MAX];
    for (uint64_t it = 1; it <= 150; it++) {
        compute_grad_neon(X_col, r_buf, N_even, stride, P, g);
        cholesky_solve(L, g, step, P);

        double alpha = 1.0;
        int accepted = 0;
        double next_dev = 0.0;
        while (alpha >= (1.0 / 65536.0)) {
            for (size_t p = 0; p < P; p++) cand[p] = beta[p] + alpha * step[p];
            if (eval_gamma_dev_and_r_neon(X_col, y, ln_y, w_pos, N_even, stride, P, cand, eta_buf, r_buf, &next_dev)) {
                double tol_d = 1e-11 * (1.0 + fabs(cur_dev));
                if (next_dev <= cur_dev + tol_d) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) return 0;

        double max_step = 0.0, max_beta = 0.0;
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

/* Vectorized NEON .2d Manning-Mullahy Modified Park Test (zero scalar libm log calls!) */
static __attribute__((noinline)) int compute_park_neon(
    const double *restrict w_pos, const double *restrict y, const double *restrict mu2,
    const double *restrict eta2, double *restrict zy_buf, size_t N_even, int need_se,
    double *restrict alpha_out, double *restrict lambda_out, double *restrict se_out) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t v_sw = zero, v_sx = zero, v_sy = zero, v_sxx = zero, v_sxy = zero, v_nok = zero;

    for (size_t i = 0; i < N_even; i += 2) {
        float64x2_t wp = vld1q_f64(w_pos + i);
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t mi = vld1q_f64(mu2 + i);
        float64x2_t zx = vld1q_f64(eta2 + i);
        float64x2_t diff = vsubq_f64(yi, mi);
        float64x2_t r2 = vmulq_f64(diff, diff);
        uint64x2_t ok = vandq_u64(vcgtq_f64(wp, zero), vcgtq_f64(r2, zero));
        float64x2_t zy = neon_ln_2d(vbslq_f64(ok, r2, one));
        vst1q_f64(zy_buf + i, zy);
        float64x2_t zw = vbslq_f64(ok, wp, zero);
        v_sw = vaddq_f64(v_sw, zw);
        v_nok = vaddq_f64(v_nok, vbslq_f64(ok, one, zero));
        v_sx = vfmaq_f64(v_sx, zw, zx);
        v_sy = vfmaq_f64(v_sy, zw, zy);
        float64x2_t zw_zx = vmulq_f64(zw, zx);
        v_sxx = vfmaq_f64(v_sxx, zw_zx, zx);
        v_sxy = vfmaq_f64(v_sxy, zw_zx, zy);
    }

    double sw = vaddvq_f64(v_sw);
    double sx = vaddvq_f64(v_sx);
    double sy = vaddvq_f64(v_sy);
    double sxx = vaddvq_f64(v_sxx);
    double sxy = vaddvq_f64(v_sxy);
    double n_ok = vaddvq_f64(v_nok);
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
    if (!(n_ok >= 3.0)) return 0;

    float64x2_t v_alp = vdupq_n_f64(alp);
    float64x2_t v_lam = vdupq_n_f64(lam);
    float64x2_t v_rss = zero;
    for (size_t i = 0; i < N_even; i += 2) {
        float64x2_t wp = vld1q_f64(w_pos + i);
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t mi = vld1q_f64(mu2 + i);
        float64x2_t zx = vld1q_f64(eta2 + i);
        float64x2_t zy = vld1q_f64(zy_buf + i);
        float64x2_t diff = vsubq_f64(yi, mi);
        float64x2_t r2 = vmulq_f64(diff, diff);
        uint64x2_t ok = vandq_u64(vcgtq_f64(wp, zero), vcgtq_f64(r2, zero));
        float64x2_t zw = vbslq_f64(ok, wp, zero);
        float64x2_t e = vsubq_f64(zy, vfmaq_f64(v_alp, v_lam, zx));
        v_rss = vfmaq_f64(v_rss, zw, vmulq_f64(e, e));
    }
    double rss = vaddvq_f64(v_rss);
    if (!is_finite_f64(rss) || rss < 0.0) return 0;
    double se = sqrt((rss / (n_ok - 2.0)) / sxx_c);
    if (!is_finite_f64(se)) return 0;
    *se_out = se;
    return 1;
}

/* Vectorized NEON .2d AME kernel supporting continuous, standalone binary, and mutually exclusive categorical groups */
static __attribute__((noinline)) void compute_ames_neon(
    const double *restrict X_col, const double *restrict w, size_t N_even, size_t stride,
    size_t P, uint64_t bin_mask, const uint8_t *restrict cat_group,
    const double *restrict beta1, const double *restrict beta2,
    const double *restrict eta1, const double *restrict eta2,
    double *restrict q_buf, double *restrict mu_buf, double *restrict ey_buf,
    double *restrict ref_buf_3n, double *restrict ame_out) {
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t w_tot_v = vdupq_n_f64(0.0);
    float64x2_t ey_v = vdupq_n_f64(0.0);
    for (size_t i = 0; i < N_even; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t qi = neon_exp_2d(vnegq_f64(vld1q_f64(eta1 + i)));
        float64x2_t mui = neon_exp_2d(vld1q_f64(eta2 + i));
        float64x2_t eyi = vdivq_f64(mui, vaddq_f64(one, qi));
        vst1q_f64(q_buf + i, qi);
        vst1q_f64(mu_buf + i, mui);
        vst1q_f64(ey_buf + i, eyi);
        w_tot_v = vaddq_f64(w_tot_v, wi);
        ey_v = vfmaq_f64(ey_v, wi, eyi);
    }
    double w_tot = vaddvq_f64(w_tot_v);
    ame_out[0] = vaddvq_f64(ey_v) / w_tot;

    uint64_t done_groups = 0;
    double *q_ref = ref_buf_3n;
    double *mu_ref = ref_buf_3n + stride;
    double *ey_ref = ref_buf_3n + 2 * stride;

    for (size_t k = 1; k < P; k++) {
        if (!((bin_mask >> k) & 1ULL)) {
            float64x2_t vb1 = vdupq_n_f64(beta1[k]);
            float64x2_t vb2 = vdupq_n_f64(beta2[k]);
            float64x2_t acc = vdupq_n_f64(0.0);
            for (size_t i = 0; i < N_even; i += 2) {
                float64x2_t wi = vld1q_f64(w + i);
                float64x2_t qi = vld1q_f64(q_buf + i);
                float64x2_t eyi = vld1q_f64(ey_buf + i);
                float64x2_t om_p = vdivq_f64(qi, vaddq_f64(one, qi));
                float64x2_t me = vmulq_f64(eyi, vfmaq_f64(vb2, om_p, vb1));
                acc = vfmaq_f64(acc, wi, me);
            }
            ame_out[k] = vaddvq_f64(acc) / w_tot;
            continue;
        }

        uint8_t g = cat_group[k];
        if (g == 0) {
            const double *xk = X_col + k * stride;
            float64x2_t eb1_pos = neon_exp_2d(vdupq_n_f64(beta1[k]));
            float64x2_t eb1_neg = neon_exp_2d(vdupq_n_f64(-beta1[k]));
            float64x2_t eb2_pos = neon_exp_2d(vdupq_n_f64(beta2[k]));
            float64x2_t eb2_neg = neon_exp_2d(vdupq_n_f64(-beta2[k]));
            float64x2_t acc = vdupq_n_f64(0.0);
            for (size_t i = 0; i < N_even; i += 2) {
                float64x2_t wi = vld1q_f64(w + i);
                float64x2_t qi = vld1q_f64(q_buf + i);
                float64x2_t mui = vld1q_f64(mu_buf + i);
                float64x2_t eyi = vld1q_f64(ey_buf + i);
                uint64x2_t is1 = vcgtq_f64(vld1q_f64(xk + i), half);

                float64x2_t q_alt = vmulq_f64(qi, vbslq_f64(is1, eb1_pos, eb1_neg));
                float64x2_t m_alt = vmulq_f64(mui, vbslq_f64(is1, eb2_neg, eb2_pos));
                float64x2_t ey_alt = vdivq_f64(m_alt, vaddq_f64(one, q_alt));
                float64x2_t diff = vbslq_f64(is1, vsubq_f64(eyi, ey_alt), vsubq_f64(ey_alt, eyi));
                acc = vfmaq_f64(acc, wi, diff);
            }
            ame_out[k] = vaddvq_f64(acc) / w_tot;
        } else {
            if ((done_groups >> g) & 1ULL) continue;
            done_groups |= (1ULL << g);

            memcpy(q_ref, q_buf, N_even * sizeof(double));
            memcpy(mu_ref, mu_buf, N_even * sizeof(double));
            for (size_t j = k; j < P; j++) {
                if (cat_group[j] != g) continue;
                const double *xj = X_col + j * stride;
                float64x2_t eb1_pos = neon_exp_2d(vdupq_n_f64(beta1[j]));
                float64x2_t eb2_neg = neon_exp_2d(vdupq_n_f64(-beta2[j]));
                for (size_t i = 0; i < N_even; i += 2) {
                    uint64x2_t is1 = vcgtq_f64(vld1q_f64(xj + i), half);
                    float64x2_t qr = vld1q_f64(q_ref + i);
                    float64x2_t mr = vld1q_f64(mu_ref + i);
                    vst1q_f64(q_ref + i, vbslq_f64(is1, vmulq_f64(qr, eb1_pos), qr));
                    vst1q_f64(mu_ref + i, vbslq_f64(is1, vmulq_f64(mr, eb2_neg), mr));
                }
            }
            for (size_t i = 0; i < N_even; i += 2) {
                float64x2_t qr = vld1q_f64(q_ref + i);
                float64x2_t mr = vld1q_f64(mu_ref + i);
                vst1q_f64(ey_ref + i, vdivq_f64(mr, vaddq_f64(one, qr)));
            }
            for (size_t j = k; j < P; j++) {
                if (cat_group[j] != g) continue;
                float64x2_t eb1_neg = neon_exp_2d(vdupq_n_f64(-beta1[j]));
                float64x2_t eb2_pos = neon_exp_2d(vdupq_n_f64(beta2[j]));
                float64x2_t acc = vdupq_n_f64(0.0);
                for (size_t i = 0; i < N_even; i += 2) {
                    float64x2_t wi = vld1q_f64(w + i);
                    float64x2_t qj = vmulq_f64(vld1q_f64(q_ref + i), eb1_neg);
                    float64x2_t mj = vmulq_f64(vld1q_f64(mu_ref + i), eb2_pos);
                    float64x2_t ey_j = vdivq_f64(mj, vaddq_f64(one, qj));
                    acc = vfmaq_f64(acc, wi, vsubq_f64(ey_j, vld1q_f64(ey_ref + i)));
                }
                ame_out[j] = vaddvq_f64(acc) / w_tot;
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
    }
    for (size_t i = 0; i < M; i += 2) {
        vst1q_f64(e_out + i, neon_exp_2d(vld1q_f64(e_in + i)));
        vst1q_f64(l_out + i, neon_ln_2d(vld1q_f64(l_in + i)));
    }
    for (size_t i = 0; i < M; i++) {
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
    double *y_work = (double *)calloc(N_pad, sizeof(double));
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

    if (!y_work || !w_norm || !w_pos || !d_ind || !ln_y || !eta1 || !eta2 || !mu2 || !v_buf ||
        !r_buf || !vx_tmp || !X_work || !y_act || !d_act || !lny_act || !w_act || !wpos_act ||
        !X_act || !link_X || !psu_mult || (B >= 2 && !boot_store)) {
        return 6;
    }

    memcpy(y_work, y_in, N * sizeof(double));
    for (size_t p = 0; p < P; p++) {
        memcpy(X_work + p * N_pad, X_in + p * N, N * sizeof(double));
    }

    uint64_t freq_hz = read_cntfrq();
    uint64_t t0 = read_cntvct();

    double w_sum_raw = 0.0;
    for (size_t i = 0; i < N; i++) w_sum_raw += w_in[i];
    double w_mean = w_sum_raw / (double)N;
    double inv_w_mean = 1.0 / w_mean;
    double w_tot = 0.0, w_pos_tot = 0.0, sum_wy = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wn = w_in[i] * inv_w_mean;
        w_norm[i] = wn;
        w_tot += wn;
        sum_wy += wn * y_work[i];
        if (y_work[i] > 0.0) {
            d_ind[i] = 1.0;
            w_pos[i] = wn;
            w_pos_tot += wn;
        } else {
            d_ind[i] = 0.0;
            w_pos[i] = 0.0;
        }
    }
    {
        const float64x2_t zero = vdupq_n_f64(0.0);
        const float64x2_t one = vdupq_n_f64(1.0);
        for (size_t i = 0; i < N_pad; i += 2) {
            float64x2_t yi = vld1q_f64(y_work + i);
            uint64x2_t pos = vcgtq_f64(yi, zero);
            float64x2_t ys = vbslq_f64(pos, yi, one);
            float64x2_t lny = neon_ln_2d(ys);
            vst1q_f64(ln_y + i, vbslq_f64(pos, lny, zero));
        }
    }
    double obs_mean_y = sum_wy / w_tot;
    double obs_pos_rate = w_pos_tot / w_tot;
    double obs_pos_mean_y = sum_wy / w_pos_tot;

    /* Part 1: Logit IRLS */
    double beta1[P_MAX];
    memset(beta1, 0, sizeof(beta1));
    double ll1 = 0.0;
    uint64_t it1 = 0;
    if (!fit_logit_irls_neon(X_work, d_ind, w_norm, N_pad, N_pad, P, beta1, eta1, v_buf, r_buf, vx_tmp, &ll1, &it1)) {
        return 8;
    }

    /* Part 2: Gamma-Log IRLS */
    double beta2[P_MAX];
    memset(beta2, 0, sizeof(beta2));
    beta2[0] = vgetq_lane_f64(neon_ln_2d(vdupq_n_f64(obs_pos_mean_y)), 0);
    double dev2 = 0.0;
    uint64_t it2 = 0;
    if (!fit_gamma_log_irls_neon(X_work, y_work, ln_y, w_pos, N_pad, N_pad, P, beta2, eta2, r_buf, vx_tmp, NULL, &dev2, &it2)) {
        return 8;
    }

    /* Compute mu2 = exp(eta2) and Pearson dispersion phi_hat with positive guard */
    float64x2_t chi2_v = vdupq_n_f64(0.0);
    for (size_t i = 0; i < N_pad; i += 2) {
        float64x2_t mu = neon_exp_2d(vld1q_f64(eta2 + i));
        vst1q_f64(mu2 + i, mu);
        float64x2_t wp = vld1q_f64(w_pos + i);
        float64x2_t r = vdivq_f64(vsubq_f64(vld1q_f64(y_work + i), mu), mu);
        chi2_v = vfmaq_f64(chi2_v, wp, vmulq_f64(r, r));
    }
    double phi_den = w_pos_tot - (double)P;
    if (!(phi_den > 0.0)) return 8;
    double phi_hat = vaddvq_f64(chi2_v) / phi_den;
    if (!(phi_hat > 0.0) || !is_finite_f64(phi_hat)) return 8;

    /* Vectorized NEON Modified Park Test */
    double park_alpha = 0.0, park_lambda = 0.0, park_se = 0.0;
    if (!compute_park_neon(w_pos, y_work, mu2, eta2, v_buf, N_pad, 1, &park_alpha, &park_lambda, &park_se)) {
        return 8;
    }

    /* Pregibon Link Test */
    for (size_t i = 0; i < N_pad; i += 2) {
        float64x2_t e2 = vld1q_f64(eta2 + i);
        vst1q_f64(link_X + i, vdupq_n_f64(1.0));
        vst1q_f64(link_X + N_pad + i, e2);
        vst1q_f64(link_X + 2 * N_pad + i, vmulq_f64(e2, e2));
    }
    double link_beta[3] = {0.0, 1.0, 0.0};
    double link_L[9];
    double link_dev = 0.0;
    uint64_t link_iters = 0;
    if (!fit_gamma_log_irls_neon(link_X, y_work, ln_y, w_pos, N_pad, N_pad, 3, link_beta, v_buf,
                                 r_buf, vx_tmp, link_L, &link_dev, &link_iters)) {
        return 8;
    }
    float64x2_t lchi2_v = vdupq_n_f64(0.0);
    for (size_t i = 0; i < N_pad; i += 2) {
        float64x2_t mu_l = neon_exp_2d(vld1q_f64(v_buf + i));
        float64x2_t wp = vld1q_f64(w_pos + i);
        float64x2_t r = vdivq_f64(vsubq_f64(vld1q_f64(y_work + i), mu_l), mu_l);
        lchi2_v = vfmaq_f64(lchi2_v, wp, vmulq_f64(r, r));
    }
    double link_phi_den = w_pos_tot - 3.0;
    if (!(link_phi_den > 0.0)) return 8;
    double link_phi = vaddvq_f64(lchi2_v) / link_phi_den;
    if (!(link_phi > 0.0) || !is_finite_f64(link_phi)) return 8;
    double e2_rhs[3] = {0.0, 0.0, 1.0};
    double e2_sol[3];
    cholesky_solve(link_L, e2_rhs, e2_sol, 3);
    double link_var2 = link_phi * e2_sol[2];
    if (!(link_var2 > 0.0) || !is_finite_f64(link_var2)) return 8;
    double link_b2_se = sqrt(link_var2);
    double link_b2_z = link_beta[2] / link_b2_se;

    /* Combined AMEs */
    compute_eta_neon(X_work, N_pad, N_pad, P, beta1, eta1);
    compute_eta_neon(X_work, N_pad, N_pad, P, beta2, eta2);
    double ame[P_MAX];
    compute_ames_neon(X_work, w_norm, N_pad, N_pad, P, bin_mask, cat_group, beta1, beta2,
                      eta1, eta2, v_buf, mu2, r_buf, link_X, ame);
    double pred_mean_y = ame[0];

    /* Stratified-Cluster Rao-Wu PSU Resampling (B replicates: beta1, beta2, AMEs, Park, Link) */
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
                    y_act[dst] = y_work[src];
                    d_act[dst] = d_ind[src];
                    lny_act[dst] = ln_y[src];
                    w_act[dst] = wa;
                    wpos_act[dst] = wa * d_ind[src];
                }
                for (size_t p = 0; p < P; p++) {
                    memcpy(X_act + p * N_pad + n_act, X_work + p * N_pad + rs, rc_g * sizeof(double));
                }
                n_act += rc_g;
            }
            size_t n_act_even = (n_act + 1U) & ~1U;
            if (n_act_even > n_act) {
                y_act[n_act] = 0.0;
                d_act[n_act] = 0.0;
                lny_act[n_act] = 0.0;
                w_act[n_act] = 0.0;
                wpos_act[n_act] = 0.0;
                for (size_t p = 0; p < P; p++) X_act[p * N_pad + n_act] = 0.0;
            }

            double rb1[P_MAX], rb2[P_MAX], rame[P_MAX];
            memcpy(rb1, beta1, P * sizeof(double));
            memcpy(rb2, beta2, P * sizeof(double));
            double r_ll = 0.0, r_dev = 0.0;
            uint64_t r_it1 = 0, r_it2 = 0;
            if (!fit_logit_irls_neon(X_act, d_act, w_act, n_act_even, N_pad, P, rb1, eta1, v_buf, r_buf, vx_tmp, &r_ll, &r_it1)) {
                return 8;
            }
            if (!fit_gamma_log_irls_neon(X_act, y_act, lny_act, wpos_act, n_act_even, N_pad, P, rb2, eta2, r_buf, vx_tmp, NULL, &r_dev, &r_it2)) {
                return 8;
            }
            compute_ames_neon(X_act, w_act, n_act_even, N_pad, P, bin_mask, cat_group, rb1, rb2,
                              eta1, eta2, v_buf, mu2, r_buf, link_X, rame);

            /* Replicate Park slope (mu2 & eta2 are fresh from compute_ames_neon!) */
            double r_pa = 0.0, r_plam = 0.0, r_pse = 0.0;
            if (!compute_park_neon(wpos_act, y_act, mu2, eta2, v_buf, n_act_even, 0, &r_pa, &r_plam, &r_pse)) {
                return 8;
            }

            /* Replicate Pregibon link_b2 (warm-started from full link_beta) */
            for (size_t i = 0; i < n_act_even; i += 2) {
                float64x2_t e2 = vld1q_f64(eta2 + i);
                vst1q_f64(link_X + i, vdupq_n_f64(1.0));
                vst1q_f64(link_X + N_pad + i, e2);
                vst1q_f64(link_X + 2 * N_pad + i, vmulq_f64(e2, e2));
            }
            double rlink_b[3] = {link_beta[0], link_beta[1], link_beta[2]};
            double rlink_dev = 0.0;
            uint64_t rlink_it = 0;
            if (!fit_gamma_log_irls_neon(link_X, y_act, lny_act, wpos_act, n_act_even, N_pad, 3,
                                         rlink_b, v_buf, r_buf, vx_tmp, NULL, &rlink_dev, &rlink_it)) {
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
