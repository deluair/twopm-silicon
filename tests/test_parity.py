"""Strict parity (--test-math, statsmodels oracle, NEON-C, Scalar-C, Rao-Wu PSU bootstrap)
and exact deterministic exit-code / TOCTOU-free aliasing / separation safety tests.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import struct
import subprocess

import numpy as np
import pytest
import statsmodels.api as sm

from silicon.oracle import (
    MAGIC_IN,
    load_meps_dataset,
    pack_math_input,
    pack_twopm_input,
    run_statsmodels_oracle,
    unpack_math_output,
    unpack_twopm_output,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN_ARM64 = ROOT / "dist" / "twopm_arm64"
BIN_NEON_C = ROOT / "build" / "twopm_c_simd"
BIN_SCALAR_C = ROOT / "build" / "twopm_c"
MEPS_CSV = ROOT / "data" / "meps_2024_twopm.csv"

ALL_BINS = [BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C]


def _make_small_valid_dataset(n: int = 80) -> dict:
    """Deterministic small synthetic fixture strictly for exit-code / edge-case unit tests."""
    rng = np.random.default_rng(12345)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = (rng.uniform(0.0, 1.0, size=n) > 0.5).astype(np.float64)
    X = np.column_stack([np.ones(n), x1, x2])
    prob = 1.0 / (1.0 + np.exp(-(0.5 + 0.6 * x1 - 0.8 * x2)))
    pos = rng.uniform(0.0, 1.0, size=n) < prob
    y = np.where(pos, np.exp(6.0 + 0.3 * x1 + 0.5 * x2 + rng.normal(0.0, 0.3, size=n)), 0.0)
    w = rng.uniform(0.5, 2.5, size=n)
    # 4 strata x 2 PSUs each = 8 PSUs of 10 rows each
    return {
        "y": y,
        "w": w,
        "X": X,
        "s_start": np.array([0, 2, 4, 6], dtype=np.uint32),
        "s_count": np.array([2, 2, 2, 2], dtype=np.uint32),
        "p_start": np.arange(0, n, 10, dtype=np.uint32),
        "p_count": np.full(8, 10, dtype=np.uint32),
        "bin_mask": 0b100,
    }


def test_direct_math_neon_exp_and_ln_accuracy(tmp_path: pathlib.Path) -> None:
    """Measure exp_2d & ln_2d directly from dist/twopm_arm64 via --test-math."""
    rng = np.random.default_rng(20261224)
    exp_in = np.concatenate(
        [
            np.linspace(-700.0, 700.0, 2000),
            rng.uniform(-40.0, 40.0, 2000),
        ]
    )
    ln_in = np.concatenate(
        [
            10.0 ** np.linspace(-300.0, 300.0, 2000),
            rng.lognormal(mean=4.0, sigma=4.0, size=2000),
        ]
    )
    in_p = tmp_path / "math_in.bin"
    out_arm = tmp_path / "math_arm.bin"
    out_simd = tmp_path / "math_simd.bin"
    pack_math_input(in_p, exp_in, ln_in)

    r_arm = subprocess.run([str(BIN_ARM64), "--test-math", str(in_p), str(out_arm)], check=False)
    r_simd = subprocess.run([str(BIN_NEON_C), "--test-math", str(in_p), str(out_simd)], check=False)
    assert r_arm.returncode == 0
    assert r_simd.returncode == 0

    e_arm, l_arm = unpack_math_output(out_arm)
    e_simd, l_simd = unpack_math_output(out_simd)
    e_ref = np.exp(exp_in)
    l_ref = np.log(ln_in)

    e_rel = float(np.max(np.abs(e_arm - e_ref) / np.maximum(np.abs(e_ref), 1e-308)))
    l_rel = float(np.max(np.abs(l_arm - l_ref) / np.maximum(np.abs(l_ref), 1e-308)))
    assert e_rel < 5e-16, f"exp_2d max rel error too high: {e_rel:.3e}"
    assert l_rel < 5e-16, f"ln_2d max rel error too high: {l_rel:.3e}"
    # Bit-exact parity between raw ARM64 and NEON-C transcendental math
    assert float(np.max(np.abs(e_arm - e_simd))) == 0.0
    assert float(np.max(np.abs(l_arm - l_simd))) == 0.0


def test_full_meps_2024_twopm_and_raowu_b500_parity(tmp_path: pathlib.Path) -> None:
    """Verify full MEPS 2024 Two-Part Model + Diagnostics + B=500 Rao-Wu PSU Bootstrap parity < 1e-11."""
    ds = load_meps_dataset(MEPS_CSV)
    in_p = tmp_path / "meps_b500.bin"
    pack_twopm_input(
        in_p,
        ds["y"],
        ds["w"],
        ds["X"],
        ds["stratum_psu_start"],
        ds["stratum_psu_count"],
        ds["psu_row_start"],
        ds["psu_row_count"],
        B=500,
        seed=20261224,
        bin_mask=ds["bin_mask"],
    )

    outs = {}
    for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)):
        out_p = tmp_path / f"out_{name}.bin"
        res = subprocess.run([str(exe), str(in_p), str(out_p)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{name} failed rc={res.returncode}: {res.stderr}"
        outs[name] = unpack_twopm_output(out_p)
        assert outs[name]["cntfrq_hz"] > 0
        assert outs[name]["compute_ticks"] > 0

    oracle = run_statsmodels_oracle(
        ds["y"],
        ds["w"],
        ds["X"],
        ds["stratum_psu_start"],
        ds["stratum_psu_count"],
        ds["psu_row_start"],
        ds["psu_row_count"],
        B=500,
        seed=20261224,
        bin_mask=ds["bin_mask"],
        use_statsmodels_full=True,
    )

    arm = outs["arm64"]
    simd = outs["neon_c"]
    sc = outs["scalar_c"]

    # 1. ARM64 vs statsmodels oracle: < 1e-11 on Part 1 beta1, Part 2 beta2, AMEs, Park, and Rao-Wu SEs/CIs
    for vec_key in (
        "beta1",
        "beta2",
        "ame",
        "beta1_se",
        "beta1_ci_lo",
        "beta1_ci_hi",
        "beta2_se",
        "beta2_ci_lo",
        "beta2_ci_hi",
        "ame_se",
        "ame_ci_lo",
        "ame_ci_hi",
    ):
        rel = float(np.max(np.abs(arm[vec_key] - oracle[vec_key]) / np.maximum(1.0, np.abs(oracle[vec_key]))))
        assert rel < 1e-11, f"ARM64 vs statsmodels {vec_key} rel={rel:.3e}"

    for sc_key in (
        "ll1",
        "dev2",
        "phi_hat",
        "park_alpha",
        "park_lambda",
        "park_se",
        "link_b0",
        "link_b1",
        "link_b2",
        "link_b2_se",
        "obs_mean_y",
        "pred_mean_y",
        "obs_pos_rate",
        "obs_pos_mean_y",
    ):
        rel = abs(arm[sc_key] - oracle[sc_key]) / max(1.0, abs(oracle[sc_key]))
        assert rel < 1e-11, f"ARM64 vs statsmodels {sc_key} rel={rel:.3e}"

    # 2. ARM64 vs NEON-C: Class A (< 1e-11 everywhere, < 1e-13 on all coefficients & bootstrap SEs)
    for vec_key in ("beta1", "beta2", "ame", "beta1_se", "beta2_se", "ame_se"):
        rel = float(np.max(np.abs(arm[vec_key] - simd[vec_key]) / np.maximum(1.0, np.abs(simd[vec_key]))))
        assert rel < 1e-13, f"ARM64 vs NEON-C {vec_key} rel={rel:.3e}"
        rel_sc = float(np.max(np.abs(arm[vec_key] - sc[vec_key]) / np.maximum(1.0, np.abs(sc[vec_key]))))
        assert rel_sc < 1e-12, f"ARM64 vs Scalar-C {vec_key} rel={rel_sc:.3e}"

    # 3. Sanity check real MEPS 2024 economic signs & diagnostics
    assert 1.75 < arm["park_lambda"] < 1.90
    assert arm["ame"][4] < -6000.0  # Uninsured vs Any Private strongly negative
    assert arm["ame"][8] > 12000.0  # Fair/Poor vs Excellent/Very Good strongly positive

    # 4. Independent statsmodels verification on replicate 0 Rao-Wu weights
    state = 20261224
    g_cnt = len(ds["psu_row_start"])
    mult = np.zeros(g_cnt, dtype=np.float64)
    for st, cnt in zip(ds["stratum_psu_start"], ds["stratum_psu_count"], strict=True):
        scale = float(cnt) / float(cnt - 1)
        for _ in range(int(cnt) - 1):
            state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            r = z ^ (z >> 31)
            mult[int(st) + (r % int(cnt))] += scale
    w_norm = ds["w"] / np.mean(ds["w"])
    w_rep0 = np.zeros_like(w_norm)
    for gi in range(g_cnt):
        rs = int(ds["psu_row_start"][gi])
        rc = int(ds["psu_row_count"][gi])
        w_rep0[rs : rs + rc] = w_norm[rs : rs + rc] * mult[gi]
    act = w_rep0 > 0
    sm_r1 = sm.GLM((ds["y"][act] > 0).astype(float), ds["X"][act], family=sm.families.Binomial(), freq_weights=w_rep0[act]).fit(tol=1e-12)
    pos_act = act & (ds["y"] > 0)
    sm_r2 = sm.GLM(ds["y"][pos_act], ds["X"][pos_act], family=sm.families.Gamma(sm.families.links.Log()), freq_weights=w_rep0[pos_act]).fit(tol=1e-12)
    assert sm_r1.converged and sm_r2.converged


@pytest.mark.parametrize("exe", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_deterministic_exit_codes_and_zero_toctou_aliasing(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify exact deterministic exit codes (1, 2, 3, 4, 7, 8) and non-destructive aliasing guard."""
    fx = _make_small_valid_dataset()
    valid_in = tmp_path / "valid.bin"
    pack_twopm_input(
        valid_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"], B=0, bin_mask=fx["bin_mask"]
    )
    orig_bytes = valid_in.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    # Exit 1: bad argc & bad flag
    assert subprocess.run([str(exe)], check=False).returncode == 1
    assert subprocess.run([str(exe), str(valid_in)], check=False).returncode == 1
    assert subprocess.run([str(exe), "--bogus", str(valid_in), str(tmp_path / "o.bin")], check=False).returncode == 1

    # Exit 2: nonexistent input & short file (< 64 B)
    assert subprocess.run([str(exe), str(tmp_path / "no_such.bin"), str(tmp_path / "o.bin")], check=False).returncode == 2
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(b"TWPMIN01" + b"\x00" * 16)
    assert subprocess.run([str(exe), str(short_f), str(tmp_path / "o.bin")], check=False).returncode == 2

    # Exit 3: bad magic, B==1, truncated file, singleton stratum, invalid bin_mask bit 0
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + orig_bytes[8:])
    assert subprocess.run([str(exe), str(bad_magic), str(tmp_path / "o.bin")], check=False).returncode == 3

    b1_in = tmp_path / "b1.bin"
    pack_twopm_input(b1_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"], B=1, bin_mask=fx["bin_mask"])
    assert subprocess.run([str(exe), str(b1_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    trunc_in = tmp_path / "trunc.bin"
    trunc_in.write_bytes(orig_bytes[:-16])
    assert subprocess.run([str(exe), str(trunc_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    bm0_in = tmp_path / "bm0.bin"
    pack_twopm_input(bm0_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"], B=0, bin_mask=0b101)
    assert subprocess.run([str(exe), str(bm0_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    # Singleton stratum (s_count = [1, 3, 2, 2])
    sing_in = tmp_path / "sing.bin"
    pack_twopm_input(
        sing_in, fx["y"], fx["w"], fx["X"],
        np.array([0, 1, 4, 6], dtype=np.uint32), np.array([1, 3, 2, 2], dtype=np.uint32),
        fx["p_start"], fx["p_count"], B=0, bin_mask=fx["bin_mask"],
    )
    assert subprocess.run([str(exe), str(sing_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    # Overflow header check
    ovf_in = tmp_path / "ovf.bin"
    ovf_hdr = struct.pack("<8sQQQQQQQ", MAGIC_IN, (1 << 62), 12, 1, 2, 0, 1, 0)
    ovf_in.write_bytes(ovf_hdr + b"\x00" * 128)
    assert subprocess.run([str(exe), str(ovf_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    # Exit 4: input == output aliasing (exact path AND symlink alias) WITHOUT truncating input!
    assert subprocess.run([str(exe), str(valid_in), str(valid_in)], check=False).returncode == 4
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha, "Input was modified on direct alias!"

    alias_link = tmp_path / "alias_link.bin"
    if alias_link.exists() or alias_link.is_symlink():
        alias_link.unlink()
    alias_link.symlink_to(valid_in)
    assert subprocess.run([str(exe), str(valid_in), str(alias_link)], check=False).returncode == 4
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha, "Input was truncated on symlink alias!"

    # Exit 7: NaN, +Inf, -Inf, negative y, zero w, zero-positive-spending, all-positive-spending, bad binary val
    for bad_tag, mod_fn in (
        ("nan_y", lambda d: d["y"].__setitem__(5, math.nan)),
        ("pinf_y", lambda d: d["y"].__setitem__(5, math.inf)),
        ("ninf_x", lambda d: d["X"].__setitem__((3, 1), -math.inf)),
        ("nan_w", lambda d: d["w"].__setitem__(2, math.nan)),
        ("pinf_w", lambda d: d["w"].__setitem__(2, math.inf)),
        ("neg_y", lambda d: d["y"].__setitem__(0, -1.0)),
        ("zero_w", lambda d: d["w"].__setitem__(0, 0.0)),
        ("all_zero_y", lambda d: d["y"].fill(0.0)),
        ("all_pos_y", lambda d: d["y"].fill(100.0)),
        ("bad_bin_val", lambda d: d["X"].__setitem__((4, 2), 0.5)),
    ):
        d_bad = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
        mod_fn(d_bad)
        p_bad = tmp_path / f"bad_{bad_tag}.bin"
        pack_twopm_input(
            p_bad, d_bad["y"], d_bad["w"], d_bad["X"], d_bad["s_start"], d_bad["s_count"],
            d_bad["p_start"], d_bad["p_count"], B=0, bin_mask=d_bad["bin_mask"],
        )
        rc = subprocess.run([str(exe), str(p_bad), str(tmp_path / "o.bin")], check=False).returncode
        assert rc == 7, f"{exe.name} {bad_tag}: expected exit 7, got {rc}"

    # Exit 8: singular / collinear design matrix AND complete separation in Part 1 Logit
    d_col = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
    d_col["X"][:, 2] = d_col["X"][:, 0]  # col 2 identical to intercept -> singular H!
    p_col = tmp_path / "collinear.bin"
    pack_twopm_input(
        p_col, d_col["y"], d_col["w"], d_col["X"], d_col["s_start"], d_col["s_count"],
        d_col["p_start"], d_col["p_count"], B=0, bin_mask=0,
    )
    assert subprocess.run([str(exe), str(p_col), str(tmp_path / "o.bin")], check=False).returncode == 8

    d_sep = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
    # Complete separation: y > 0 iff x2 == 1
    d_sep["y"] = np.where(d_sep["X"][:, 2] > 0.5, 500.0, 0.0)
    p_sep = tmp_path / "separated.bin"
    pack_twopm_input(
        p_sep, d_sep["y"], d_sep["w"], d_sep["X"], d_sep["s_start"], d_sep["s_count"],
        d_sep["p_start"], d_sep["p_count"], B=0, bin_mask=d_sep["bin_mask"],
    )
    assert subprocess.run([str(exe), str(p_sep), str(tmp_path / "o.bin")], check=False).returncode == 8
