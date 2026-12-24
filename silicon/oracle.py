"""Independent statsmodels & NumPy reference oracle + binary I/O pack/unpack for twopm-silicon."""

from __future__ import annotations

import pathlib
import struct
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

MAGIC_IN = b"TWPMIN01"
MAGIC_OUT = b"TWPMOT01"
MAGIC_MATH_IN = b"TWPMMTH1"
MAGIC_MATH_OUT = b"TWPMMTO1"

COVARIATE_NAMES = [
    "intercept",
    "age_10",
    "female",
    "ins_public",
    "ins_uninsured",
    "pov_poor_near",
    "pov_low",
    "health_good",
    "health_fair_poor",
    "diabetes",
    "hypertension",
    "chd",
]
BINARY_MASK = sum(1 << i for i in range(2, len(COVARIATE_NAMES)))


def ticks_to_ns(ticks: int, freq_hz: int) -> float:
    """Overflow-safe conversion from CNTVCT_EL0 ticks and CNTFRQ_EL0 Hz to nanoseconds."""
    if freq_hz <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0 frequency: {freq_hz}")
    sec = ticks // freq_hz
    rem = ticks % freq_hz
    return float(sec * 1_000_000_000 + (rem * 1_000_000_000) / freq_hz)


def load_meps_dataset(csv_path: pathlib.Path) -> dict:
    """Load pinned MEPS 2024 CSV (already sorted by VARSTR, VARPSU, DUPERSID) into survey arrays."""
    df = pd.read_csv(csv_path)
    n = len(df)
    y = df["TOTEXP24"].to_numpy(dtype=np.float64)
    w = df["PERWT24F"].to_numpy(dtype=np.float64)

    cols = [np.ones(n, dtype=np.float64)]
    for name in COVARIATE_NAMES[1:]:
        cols.append(df[name].to_numpy(dtype=np.float64))
    X = np.column_stack(cols)  # (N, P)

    varstr = df["VARSTR"].to_numpy(dtype=np.int64)
    varpsu = df["VARPSU"].to_numpy(dtype=np.int64)

    stratum_psu_start: list[int] = []
    stratum_psu_count: list[int] = []
    psu_row_start: list[int] = []
    psu_row_count: list[int] = []

    idx = 0
    g = 0
    while idx < n:
        s_val = varstr[idx]
        s_start_g = g
        while idx < n and varstr[idx] == s_val:
            p_val = varpsu[idx]
            r_start = idx
            while idx < n and varstr[idx] == s_val and varpsu[idx] == p_val:
                idx += 1
            psu_row_start.append(r_start)
            psu_row_count.append(idx - r_start)
            g += 1
        stratum_psu_start.append(s_start_g)
        stratum_psu_count.append(g - s_start_g)

    return {
        "y": y,
        "w": w,
        "X": X,
        "stratum_psu_start": np.asarray(stratum_psu_start, dtype=np.uint32),
        "stratum_psu_count": np.asarray(stratum_psu_count, dtype=np.uint32),
        "psu_row_start": np.asarray(psu_row_start, dtype=np.uint32),
        "psu_row_count": np.asarray(psu_row_count, dtype=np.uint32),
        "bin_mask": BINARY_MASK,
        "covariates": list(COVARIATE_NAMES),
    }


def pack_twopm_input(
    path: pathlib.Path,
    y: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    stratum_psu_start: np.ndarray,
    stratum_psu_count: np.ndarray,
    psu_row_start: np.ndarray,
    psu_row_count: np.ndarray,
    B: int = 500,
    seed: int = 20261224,
    bin_mask: int = BINARY_MASK,
) -> bytes:
    """Serialize Two-Part Model input into the 16-byte-aligned TWPMIN01 binary format."""
    y = np.ascontiguousarray(y, dtype="<f8")
    w = np.ascontiguousarray(w, dtype="<f8")
    X = np.ascontiguousarray(X, dtype="<f8")
    n, p = X.shape
    h = len(stratum_psu_start)
    g = len(psu_row_start)

    hdr = struct.pack("<8sQQQQQQQ", MAGIC_IN, n, p, h, g, B, seed, bin_mask)
    meta = (
        np.ascontiguousarray(stratum_psu_start, dtype="<u4").tobytes()
        + np.ascontiguousarray(stratum_psu_count, dtype="<u4").tobytes()
        + np.ascontiguousarray(psu_row_start, dtype="<u4").tobytes()
        + np.ascontiguousarray(psu_row_count, dtype="<u4").tobytes()
    )
    pad_len = (16 - ((len(hdr) + len(meta)) % 16)) % 16
    # Column-major X_col[P][N]
    x_col = np.ascontiguousarray(X.T, dtype="<f8").tobytes()
    blob = hdr + meta + (b"\x00" * pad_len) + y.tobytes() + w.tobytes() + x_col
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


def unpack_twopm_output(path: pathlib.Path) -> dict:
    """Parse TWPMOT01 binary output file."""
    raw = path.read_bytes()
    if len(raw) < 192:
        raise ValueError(f"Output file too short: {len(raw)} B")
    magic, n, p, B, cntfrq_hz, compute_ticks, iters_packed, n_pos = struct.unpack("<8sQQQQQQQ", raw[:64])
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {magic!r}")
    expected = 64 + 128 + (12 * p) * 8
    if len(raw) != expected:
        raise ValueError(f"Output byte length {len(raw)} != expected {expected}")

    scalars = struct.unpack("<16d", raw[64:192])
    arr = np.frombuffer(raw[192:], dtype="<f8").copy()
    off = 0

    def take(k: int) -> np.ndarray:
        nonlocal off
        out = arr[off : off + k]
        off += k
        return out

    return {
        "N": int(n),
        "P": int(p),
        "B": int(B),
        "cntfrq_hz": int(cntfrq_hz),
        "compute_ticks": int(compute_ticks),
        "compute_ns": ticks_to_ns(int(compute_ticks), int(cntfrq_hz)),
        "part1_iters": int(iters_packed & 0xFFFF),
        "part2_iters": int((iters_packed >> 16) & 0xFFFF),
        "link_iters": int((iters_packed >> 32) & 0xFFFF),
        "n_pos": int(n_pos),
        "ll1": float(scalars[0]),
        "dev2": float(scalars[1]),
        "phi_hat": float(scalars[2]),
        "park_alpha": float(scalars[3]),
        "park_lambda": float(scalars[4]),
        "park_se": float(scalars[5]),
        "link_b0": float(scalars[6]),
        "link_b1": float(scalars[7]),
        "link_b2": float(scalars[8]),
        "link_b2_se": float(scalars[9]),
        "link_b2_z": float(scalars[10]),
        "obs_mean_y": float(scalars[11]),
        "pred_mean_y": float(scalars[12]),
        "obs_pos_rate": float(scalars[13]),
        "obs_pos_mean_y": float(scalars[14]),
        "w_mean_scale": float(scalars[15]),
        "beta1": take(p),
        "beta2": take(p),
        "ame": take(p),
        "beta1_se": take(p),
        "beta1_ci_lo": take(p),
        "beta1_ci_hi": take(p),
        "beta2_se": take(p),
        "beta2_ci_lo": take(p),
        "beta2_ci_hi": take(p),
        "ame_se": take(p),
        "ame_ci_lo": take(p),
        "ame_ci_hi": take(p),
    }


def pack_math_input(path: pathlib.Path, exp_in: np.ndarray, ln_in: np.ndarray) -> bytes:
    e = np.ascontiguousarray(exp_in, dtype="<f8")
    l_arr = np.ascontiguousarray(ln_in, dtype="<f8")
    assert e.ndim == 1 and l_arr.ndim == 1 and len(e) == len(l_arr) and (len(e) % 2 == 0)
    blob = struct.pack("<8sQ", MAGIC_MATH_IN, len(e)) + e.tobytes() + l_arr.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


def unpack_math_output(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, m = struct.unpack("<8sQ", raw[:16])
    assert magic == MAGIC_MATH_OUT
    arr = np.frombuffer(raw[16:], dtype="<f8").copy()
    assert len(arr) == 2 * m
    return arr[:m], arr[m:]


def _splitmix64_step(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def _compute_ames(
    X: np.ndarray, w: np.ndarray, beta1: np.ndarray, beta2: np.ndarray, bin_mask: int
) -> np.ndarray:
    p_dim = X.shape[1]
    eta1 = X @ beta1
    eta2 = X @ beta2
    p_hat = 1.0 / (1.0 + np.exp(-eta1))
    mu_hat = np.exp(eta2)
    w_tot = float(np.sum(w))
    ame = np.empty(p_dim, dtype=np.float64)
    ame[0] = float(np.sum(w * p_hat * mu_hat) / w_tot)
    for k in range(1, p_dim):
        if (bin_mask >> k) & 1:
            e1_0 = eta1 - X[:, k] * beta1[k]
            e1_1 = e1_0 + beta1[k]
            e2_0 = eta2 - X[:, k] * beta2[k]
            e2_1 = e2_0 + beta2[k]
            ey1 = (1.0 / (1.0 + np.exp(-e1_1))) * np.exp(e2_1)
            ey0 = (1.0 / (1.0 + np.exp(-e1_0))) * np.exp(e2_0)
            ame[k] = float(np.sum(w * (ey1 - ey0)) / w_tot)
        else:
            me = p_hat * (1.0 - p_hat) * beta1[k] * mu_hat + p_hat * mu_hat * beta2[k]
            ame[k] = float(np.sum(w * me) / w_tot)
    return ame


def _fit_logit_irls(
    X: np.ndarray, d: np.ndarray, w: np.ndarray, beta_init: np.ndarray | None = None
) -> tuple[np.ndarray, float, int]:
    beta = np.zeros(X.shape[1], dtype=np.float64) if beta_init is None else beta_init.copy()

    def ll(b: np.ndarray) -> float:
        eta = X @ b
        if np.any(np.abs(eta) > 300.0):
            return float("-inf")
        softplus = np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta)))
        return float(np.sum(w * (d * eta - softplus)))

    cur_ll = ll(beta)
    for it in range(1, 41):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        g_vec = X.T @ (w * (d - p))
        v = w * p * (1.0 - p)
        H = (X * v[:, None]).T @ X
        L = np.linalg.cholesky(H)
        step = np.linalg.solve(L.T, np.linalg.solve(L, g_vec))
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 65536.0:
            cand = beta + alpha * step
            cand_ll = ll(cand)
            if np.isfinite(cand_ll) and cand_ll >= cur_ll - 1e-11 * (1.0 + abs(cur_ll)):
                beta = cand
                cur_ll = cand_ll
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            raise RuntimeError("Logit step-halving failed")
        if float(np.max(np.abs(alpha * step))) < 1e-11:
            return beta, cur_ll, it
    raise RuntimeError("Logit IRLS did not converge")


def _fit_gamma_log_irls(
    X: np.ndarray,
    y: np.ndarray,
    ln_y: np.ndarray,
    w_pos: np.ndarray,
    beta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    H = (X * w_pos[:, None]).T @ X
    L = np.linalg.cholesky(H)
    if beta_init is None:
        beta = np.zeros(X.shape[1], dtype=np.float64)
        beta[0] = float(np.log(np.sum(w_pos * y) / np.sum(w_pos)))
    else:
        beta = beta_init.copy()

    def dev(b: np.ndarray) -> float:
        eta = X @ b
        if np.any(np.abs(eta) > 300.0):
            return float("inf")
        mu = np.exp(eta)
        return float(2.0 * np.sum(w_pos * ((y - mu) / mu - (ln_y - eta))))

    cur_dev = dev(beta)
    for it in range(1, 51):
        eta = X @ beta
        mu = np.exp(eta)
        g_vec = X.T @ (w_pos * (y / mu - 1.0))
        step = np.linalg.solve(L.T, np.linalg.solve(L, g_vec))
        alpha = 1.0
        accepted = False
        while alpha >= 1.0 / 65536.0:
            cand = beta + alpha * step
            cand_dev = dev(cand)
            if np.isfinite(cand_dev) and cand_dev <= cur_dev + 1e-11 * (1.0 + abs(cur_dev)):
                beta = cand
                cur_dev = cand_dev
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            raise RuntimeError("Gamma-Log step-halving failed")
        if float(np.max(np.abs(alpha * step))) < 1e-11:
            return beta, cur_dev, it
    raise RuntimeError("Gamma-Log IRLS did not converge")


def run_statsmodels_oracle(
    y: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    stratum_psu_start: np.ndarray,
    stratum_psu_count: np.ndarray,
    psu_row_start: np.ndarray,
    psu_row_count: np.ndarray,
    B: int = 500,
    seed: int = 20261224,
    bin_mask: int = BINARY_MASK,
    use_statsmodels_full: bool = True,
) -> dict:
    """Run Two-Part Model with statsmodels full-sample oracle + seeded Rao-Wu PSU bootstrap.

    Compute-only wall-clock timing excludes input loading/validation.
    """
    n, p = X.shape
    g_cnt = len(psu_row_start)
    t0 = time.perf_counter_ns()

    w_mean = float(np.mean(w))
    w_norm = w / w_mean
    pos = y > 0.0
    d = pos.astype(np.float64)
    n_pos = int(np.sum(pos))

    w_tot = float(np.sum(w_norm))
    w_pos_tot = float(np.sum(w_norm[pos]))
    obs_mean_y = float(np.sum(w_norm * y) / w_tot)
    obs_pos_rate = float(w_pos_tot / w_tot)
    obs_pos_mean_y = float(np.sum(w_norm[pos] * y[pos]) / w_pos_tot)

    if use_statsmodels_full:
        m1 = sm.GLM(d, X, family=sm.families.Binomial(), freq_weights=w_norm).fit(tol=1e-12, maxiter=100)
        beta1 = np.asarray(m1.params, dtype=np.float64)
        ll1 = float(m1.llf)
        it1 = int(m1.fit_history["iteration"])

        m2 = sm.GLM(
            y[pos], X[pos], family=sm.families.Gamma(sm.families.links.Log()), freq_weights=w_norm[pos]
        ).fit(tol=1e-12, maxiter=100)
        beta2 = np.asarray(m2.params, dtype=np.float64)
        dev2 = float(m2.deviance)
        phi_hat = float(m2.scale)
        it2 = int(m2.fit_history["iteration"])

        eta2_pos = X[pos] @ beta2
        mu2_pos = np.exp(eta2_pos)
        resid2 = (y[pos] - mu2_pos) ** 2
        ok_r = resid2 > 0.0
        park_X = np.column_stack([np.ones(int(np.sum(ok_r))), eta2_pos[ok_r]])
        park_fit = sm.WLS(np.log(resid2[ok_r]), park_X, weights=w_norm[pos][ok_r]).fit()
        park_alpha = float(park_fit.params[0])
        park_lambda = float(park_fit.params[1])
        park_se = float(park_fit.bse[1])

        link_X = np.column_stack([np.ones(n_pos), eta2_pos, eta2_pos**2])
        link_fit = sm.GLM(
            y[pos], link_X, family=sm.families.Gamma(sm.families.links.Log()), freq_weights=w_norm[pos]
        ).fit(tol=1e-12, maxiter=100)
        link_b0 = float(link_fit.params[0])
        link_b1 = float(link_fit.params[1])
        link_b2 = float(link_fit.params[2])
        link_b2_se = float(link_fit.bse[2])
        link_b2_z = float(link_fit.tvalues[2])
        link_iters = int(link_fit.fit_history["iteration"])
    else:
        ln_y = np.zeros(n, dtype=np.float64)
        ln_y[pos] = np.log(y[pos])
        w_pos = np.where(pos, w_norm, 0.0)
        beta1, ll1, it1 = _fit_logit_irls(X, d, w_norm)
        beta2, dev2, it2 = _fit_gamma_log_irls(X, y, ln_y, w_pos)
        eta2_pos = X[pos] @ beta2
        mu2_pos = np.exp(eta2_pos)
        phi_hat = float(np.sum(w_norm[pos] * ((y[pos] - mu2_pos) / mu2_pos) ** 2) / (w_pos_tot - p))

        resid2 = (y[pos] - mu2_pos) ** 2
        ok_r = resid2 > 0.0
        zx = eta2_pos[ok_r]
        zy = np.log(resid2[ok_r])
        zw = w_norm[pos][ok_r]
        sw = float(np.sum(zw))
        sx = float(np.sum(zw * zx))
        sy = float(np.sum(zw * zy))
        sxx = float(np.sum(zw * zx * zx))
        sxy = float(np.sum(zw * zx * zy))
        xbar = sx / sw
        ybar = sy / sw
        sxx_c = sxx - sw * xbar * xbar
        sxy_c = sxy - sw * xbar * ybar
        park_lambda = sxy_c / sxx_c
        park_alpha = ybar - park_lambda * xbar
        rss = float(np.sum(zw * (zy - (park_alpha + park_lambda * zx)) ** 2))
        n_ok = int(np.sum(ok_r))
        park_se = float(np.sqrt((rss / (n_ok - 2.0)) / sxx_c))

        link_X = np.column_stack([np.ones(n_pos), eta2_pos, eta2_pos**2])
        ln_y_pos = ln_y[pos]
        lb, _, link_iters = _fit_gamma_log_irls(link_X, y[pos], ln_y_pos, w_norm[pos])
        link_b0, link_b1, link_b2 = float(lb[0]), float(lb[1]), float(lb[2])
        mu_l = np.exp(link_X @ lb)
        phi_l = float(np.sum(w_norm[pos] * ((y[pos] - mu_l) / mu_l) ** 2) / (w_pos_tot - 3.0))
        H_l = (link_X * w_norm[pos][:, None]).T @ link_X
        inv_H_l = np.linalg.inv(H_l)
        link_b2_se = float(np.sqrt(phi_l * inv_H_l[2, 2]))
        link_b2_z = link_b2 / link_b2_se

    ame = _compute_ames(X, w_norm, beta1, beta2, bin_mask)
    pred_mean_y = float(ame[0])

    beta1_se = np.zeros(p, dtype=np.float64)
    beta1_ci_lo = np.zeros(p, dtype=np.float64)
    beta1_ci_hi = np.zeros(p, dtype=np.float64)
    beta2_se = np.zeros(p, dtype=np.float64)
    beta2_ci_lo = np.zeros(p, dtype=np.float64)
    beta2_ci_hi = np.zeros(p, dtype=np.float64)
    ame_se = np.zeros(p, dtype=np.float64)
    ame_ci_lo = np.zeros(p, dtype=np.float64)
    ame_ci_hi = np.zeros(p, dtype=np.float64)

    if B >= 2:
        ln_y_all = np.zeros(n, dtype=np.float64)
        ln_y_all[pos] = np.log(y[pos])

        psu_starts = [int(v) for v in psu_row_start]
        psu_counts = [int(v) for v in psu_row_count]
        s_starts = [int(v) for v in stratum_psu_start]
        s_counts = [int(v) for v in stratum_psu_count]

        b1_draws = np.empty((B, p), dtype=np.float64)
        b2_draws = np.empty((B, p), dtype=np.float64)
        ame_draws = np.empty((B, p), dtype=np.float64)

        state = int(seed) & 0xFFFFFFFFFFFFFFFF
        for rep in range(B):
            mult = np.zeros(g_cnt, dtype=np.float64)
            for st, cnt in zip(s_starts, s_counts, strict=True):
                scale = float(cnt) / float(cnt - 1)
                for _ in range(cnt - 1):
                    state, r = _splitmix64_step(state)
                    mult[st + (r % cnt)] += scale

            # Gather active PSU rows (identical mathematical sum to full vector with zero weights)
            slices = []
            w_slices = []
            for gi in range(g_cnt):
                m_val = mult[gi]
                if m_val > 0.0:
                    rs = psu_starts[gi]
                    re = rs + psu_counts[gi]
                    slices.append(slice(rs, re))
                    w_slices.append(w_norm[rs:re] * m_val)

            X_a = np.concatenate([X[sl] for sl in slices], axis=0)
            y_a = np.concatenate([y[sl] for sl in slices], axis=0)
            d_a = np.concatenate([d[sl] for sl in slices], axis=0)
            lny_a = np.concatenate([ln_y_all[sl] for sl in slices], axis=0)
            w_a = np.concatenate(w_slices, axis=0)
            w_pos_a = np.where(y_a > 0.0, w_a, 0.0)

            rb1, _, _ = _fit_logit_irls(X_a, d_a, w_a, beta_init=beta1)
            rb2, _, _ = _fit_gamma_log_irls(X_a, y_a, lny_a, w_pos_a, beta_init=beta2)
            r_ame = _compute_ames(X_a, w_a, rb1, rb2, bin_mask)

            b1_draws[rep] = rb1
            b2_draws[rep] = rb2
            ame_draws[rep] = r_ame

        def summarize(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            se = np.std(mat, axis=0, ddof=1)
            lo = np.percentile(mat, 2.5, axis=0)
            hi = np.percentile(mat, 97.5, axis=0)
            return se, lo, hi

        beta1_se, beta1_ci_lo, beta1_ci_hi = summarize(b1_draws)
        beta2_se, beta2_ci_lo, beta2_ci_hi = summarize(b2_draws)
        ame_se, ame_ci_lo, ame_ci_hi = summarize(ame_draws)

    compute_ns = float(time.perf_counter_ns() - t0)

    return {
        "N": n,
        "P": p,
        "B": B,
        "compute_ns": compute_ns,
        "part1_iters": it1,
        "part2_iters": it2,
        "link_iters": link_iters,
        "n_pos": n_pos,
        "ll1": ll1,
        "dev2": dev2,
        "phi_hat": phi_hat,
        "park_alpha": park_alpha,
        "park_lambda": park_lambda,
        "park_se": park_se,
        "link_b0": link_b0,
        "link_b1": link_b1,
        "link_b2": link_b2,
        "link_b2_se": link_b2_se,
        "link_b2_z": link_b2_z,
        "obs_mean_y": obs_mean_y,
        "pred_mean_y": pred_mean_y,
        "obs_pos_rate": obs_pos_rate,
        "obs_pos_mean_y": obs_pos_mean_y,
        "w_mean_scale": w_mean,
        "beta1": beta1,
        "beta2": beta2,
        "ame": ame,
        "beta1_se": beta1_se,
        "beta1_ci_lo": beta1_ci_lo,
        "beta1_ci_hi": beta1_ci_hi,
        "beta2_se": beta2_se,
        "beta2_ci_lo": beta2_ci_lo,
        "beta2_ci_hi": beta2_ci_hi,
        "ame_se": ame_se,
        "ame_ci_lo": ame_ci_lo,
        "ame_ci_hi": ame_ci_hi,
    }
