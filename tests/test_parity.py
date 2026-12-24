"""Strict parity (--test-math incl. subnormals, statsmodels oracle, NEON-C, Scalar-C,
Rao-Wu PSU bootstrap incl. Park/Pregibon, replicate-0 statsmodels check, categorical AMEs)
and exact deterministic exit-code (1..8) / TOCTOU-free aliasing / post-compute finiteness tests.
"""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pytest
import statsmodels.api as sm

from silicon.oracle import (
    CAT_GROUPS,
    MAGIC_IN,
    _compute_ames,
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


def _true_rel_err(a: np.ndarray | float, b: np.ndarray | float) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb) / np.maximum(np.abs(bb), 1e-308)))


def _make_small_valid_dataset(n: int = 80) -> dict:
    """Deterministic small synthetic fixture strictly for exit-code / edge-case unit tests."""
    rng = np.random.default_rng(12345)
    x1 = rng.normal(0.0, 1.0, size=n)
    cat = rng.choice([0, 1, 2], size=n, p=[0.4, 0.3, 0.3])
    x2 = (cat == 1).astype(np.float64)
    x3 = (cat == 2).astype(np.float64)
    X = np.column_stack([np.ones(n), x1, x2, x3])
    prob = 1.0 / (1.0 + np.exp(-(0.5 + 0.6 * x1 - 0.8 * x2 + 0.4 * x3)))
    pos = rng.uniform(0.0, 1.0, size=n) < prob
    y = np.where(pos, np.exp(6.0 + 0.3 * x1 + 0.5 * x2 - 0.2 * x3 + rng.normal(0.0, 0.3, size=n)), 0.0)
    w = rng.uniform(0.5, 2.5, size=n)
    return {
        "y": y,
        "w": w,
        "X": X,
        "s_start": np.array([0, 2, 4, 6], dtype=np.uint32),
        "s_count": np.array([2, 2, 2, 2], dtype=np.uint32),
        "p_start": np.arange(0, n, 10, dtype=np.uint32),
        "p_count": np.full(8, 10, dtype=np.uint32),
        "bin_mask": 0b1100,
        "cat_groups": np.array([0, 0, 1, 1], dtype=np.uint8),
    }


def test_direct_math_neon_exp_and_ln_including_subnormals(tmp_path: pathlib.Path) -> None:
    """Measure exp_2d & subnormal-safe ln_2d directly from dist/twopm_arm64 via --test-math."""
    rng = np.random.default_rng(20261224)
    subnormals = np.array(
        [
            5e-324,  # smallest positive IEEE-754 binary64 subnormal (2^-1074)
            1e-323,
            1e-320,
            1e-315,
            1e-310,
            2.225073858507201e-308,  # largest subnormal
            2.2250738585072014e-308,  # DBL_MIN (smallest normal)
            1e-307,
        ],
        dtype=np.float64,
    )
    exp_in = np.concatenate(
        [
            np.linspace(-700.0, 700.0, 2000),
            rng.uniform(-40.0, 40.0, 2000),
            np.linspace(-700.0, 700.0, len(subnormals)),
        ]
    )
    ln_in = np.concatenate(
        [
            10.0 ** np.linspace(-300.0, 300.0, 2000),
            rng.lognormal(mean=4.0, sigma=4.0, size=2000),
            subnormals,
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
    assert l_rel < 5e-16, f"ln_2d max rel error (incl. subnormals) too high: {l_rel:.3e}"
    # Explicit subnormal spot check: ln(5e-324) == -744.4400719213812 within <= 2 ULP
    sub_arm = l_arm[-len(subnormals) :]
    sub_ref = np.log(subnormals)
    ulps = np.abs(sub_arm - sub_ref) / np.spacing(np.abs(sub_ref))
    assert float(np.max(ulps)) <= 2.0, f"Subnormal ln_2d exceeded 2 ULP: {ulps}"
    assert abs(float(sub_arm[0]) - math.log(5e-324)) < 1e-12
    # Bit-exact parity between raw ARM64 and NEON-C across normal + subnormal ranges
    assert float(np.max(np.abs(e_arm - e_simd))) == 0.0
    assert float(np.max(np.abs(l_arm - l_simd))) == 0.0


def test_full_meps_2024_twopm_and_raowu_b500_parity(tmp_path: pathlib.Path) -> None:
    """Verify MEPS 2024 Two-Part Model + Categorical AMEs + Park/Pregibon + B=500 Rao-Wu parity."""
    ds = load_meps_dataset(MEPS_CSV)
    in_b0 = tmp_path / "meps_b0.bin"
    in_b500 = tmp_path / "meps_b500.bin"
    for p_out, b_val in ((in_b0, 0), (in_b500, 500)):
        pack_twopm_input(
            p_out,
            ds["y"],
            ds["w"],
            ds["X"],
            ds["stratum_psu_start"],
            ds["stratum_psu_count"],
            ds["psu_row_start"],
            ds["psu_row_count"],
            B=b_val,
            seed=20261224,
            bin_mask=ds["bin_mask"],
            cat_groups=ds["cat_groups"],
        )

    outs_b0 = {}
    outs_b500 = {}
    for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)):
        for tag, inp, store in (("b0", in_b0, outs_b0), ("b500", in_b500, outs_b500)):
            out_p = tmp_path / f"out_{name}_{tag}.bin"
            res = subprocess.run([str(exe), str(inp), str(out_p)], capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"{name} {tag} failed rc={res.returncode}: {res.stderr}"
            store[name] = unpack_twopm_output(out_p)
            assert store[name]["cntfrq_hz"] > 0
            assert store[name]["compute_ticks"] > 0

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
        cat_groups=ds["cat_groups"],
        use_statsmodels_full=True,
    )

    arm = outs_b500["arm64"]
    simd = outs_b500["neon_c"]
    sc = outs_b500["scalar_c"]

    # 1. B=0 vs B=500 point & diagnostic identity on ARM64
    for key in (
        "beta1",
        "beta2",
        "ame",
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
        "link_b2_z",
    ):
        assert _true_rel_err(outs_b0["arm64"][key], arm[key]) == 0.0
        assert _true_rel_err(outs_b0["arm64"][key], outs_b0["neon_c"][key]) < 5e-11
        assert _true_rel_err(outs_b0["arm64"][key], outs_b0["scalar_c"][key]) < 5e-10

    # 2. True unfloored relative parity: ARM64 vs statsmodels + NumPy IRLS oracle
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
        rel = _true_rel_err(arm[vec_key], oracle[vec_key])
        assert rel < 1e-10, f"ARM64 vs oracle {vec_key} true_rel={rel:.3e}"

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
        "link_b2_z",
        "obs_mean_y",
        "pred_mean_y",
        "obs_pos_rate",
        "obs_pos_mean_y",
        "park_lambda_boot_se",
        "park_lambda_ci_lo",
        "park_lambda_ci_hi",
        "link_b2_boot_se",
        "link_b2_ci_lo",
        "link_b2_ci_hi",
    ):
        rel = _true_rel_err(arm[sc_key], oracle[sc_key])
        assert rel < 1e-10, f"ARM64 vs oracle {sc_key} true_rel={rel:.3e}"

    # 3. ARM64 vs NEON-C & Scalar-C: strict true relative parity across ALL vectors + diagnostics
    for vec_key in ("beta1", "beta2", "ame", "beta1_se", "beta2_se", "ame_se"):
        assert _true_rel_err(arm[vec_key], simd[vec_key]) < 1e-12
        assert _true_rel_err(arm[vec_key], sc[vec_key]) < 1e-12
    for sc_key in ("park_lambda", "park_se", "link_b2", "link_b2_se", "link_b2_z", "park_lambda_ci_lo", "link_b2_ci_lo"):
        assert _true_rel_err(arm[sc_key], simd[sc_key]) < 5e-11
        assert _true_rel_err(arm[sc_key], sc[sc_key]) < 5e-10

    # 4. Exact mutually exclusive categorical MEPS 2024 AMEs & survey-clustered diagnostic CIs
    assert abs(arm["ame"][3] - (-2335.37)) < 0.02  # Public vs Private
    assert abs(arm["ame"][4] - (-8518.91)) < 0.02  # Uninsured vs Private
    assert abs(arm["ame"][5] - (-314.95)) < 0.02   # Poor/Near-Poor vs Middle/High
    assert abs(arm["ame"][6] - (-2333.26)) < 0.02  # Low Income vs Middle/High
    assert abs(arm["ame"][7] - 3662.38) < 0.02     # Good vs Exc/VG Health
    assert abs(arm["ame"][8] - 13781.59) < 0.02    # Fair/Poor vs Exc/VG Health
    assert 1.74 < arm["park_lambda_ci_lo"] < 1.76
    assert 1.89 < arm["park_lambda_ci_hi"] < 1.92
    assert -0.11 < arm["link_b2_ci_lo"] < -0.09
    assert -0.035 < arm["link_b2_ci_hi"] < -0.015

    # 5. Independent statsmodels numerical parity check on Rao-Wu replicate 0!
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
    sm_r1 = sm.GLM(
        (ds["y"][act] > 0).astype(float), ds["X"][act], family=sm.families.Binomial(), freq_weights=w_rep0[act]
    ).fit(tol=1e-12, maxiter=200)
    pos_act = act & (ds["y"] > 0)
    sm_r2 = sm.GLM(
        ds["y"][pos_act], ds["X"][pos_act], family=sm.families.Gamma(sm.families.links.Log()), freq_weights=w_rep0[pos_act]
    ).fit(tol=1e-12, maxiter=200)
    assert sm_r1.converged and sm_r2.converged
    sm_r_ame = _compute_ames(
        ds["X"][act], w_rep0[act], np.asarray(sm_r1.params), np.asarray(sm_r2.params), ds["bin_mask"], CAT_GROUPS
    )
    # Run ARM64 directly on replicate-0 active subset (B=0) and compare numerically against statsmodels!
    n_a = int(np.sum(act))
    rep0_in = tmp_path / "rep0_b0.bin"
    rep0_out = tmp_path / "rep0_arm64.bin"
    pack_twopm_input(
        rep0_in,
        ds["y"][act],
        w_rep0[act],
        ds["X"][act],
        np.array([0], dtype=np.uint32),
        np.array([2], dtype=np.uint32),
        np.array([0, n_a // 2], dtype=np.uint32),
        np.array([n_a // 2, n_a - n_a // 2], dtype=np.uint32),
        B=0,
        bin_mask=ds["bin_mask"],
        cat_groups=ds["cat_groups"],
    )
    assert subprocess.run([str(BIN_ARM64), str(rep0_in), str(rep0_out)], check=False).returncode == 0
    arm_rep0 = unpack_twopm_output(rep0_out)
    assert _true_rel_err(arm_rep0["beta1"], sm_r1.params) < 1e-11
    assert _true_rel_err(arm_rep0["beta2"], sm_r2.params) < 1e-11
    assert _true_rel_err(arm_rep0["ame"], sm_r_ame) < 1e-11


@pytest.mark.parametrize("exe", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_deterministic_exit_codes_1_through_8_and_guards(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify ALL exact deterministic exit codes (1..8), aliasing (direct/symlink/hardlink),
    and post-compute negative-dispersion / NaN-output rejection across all three native engines."""
    fx = _make_small_valid_dataset()
    valid_in = tmp_path / "valid.bin"
    pack_twopm_input(
        valid_in,
        fx["y"],
        fx["w"],
        fx["X"],
        fx["s_start"],
        fx["s_count"],
        fx["p_start"],
        fx["p_count"],
        B=0,
        bin_mask=fx["bin_mask"],
        cat_groups=fx["cat_groups"],
    )
    orig_bytes = valid_in.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    # Exit 1: bad argc & bad flag
    assert subprocess.run([str(exe)], check=False).returncode == 1
    assert subprocess.run([str(exe), str(valid_in)], check=False).returncode == 1
    assert subprocess.run([str(exe), "--bogus", str(valid_in), str(tmp_path / "o.bin")], check=False).returncode == 1

    # Exit 2: nonexistent input & short file (< 96 B)
    assert subprocess.run([str(exe), str(tmp_path / "no_such.bin"), str(tmp_path / "o.bin")], check=False).returncode == 2
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(MAGIC_IN + b"\x00" * 32)
    assert subprocess.run([str(exe), str(short_f), str(tmp_path / "o.bin")], check=False).returncode == 2

    # Exit 3: bad magic, B==1, truncated, bad bin_mask, bad cat_group, singleton stratum, overflow
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + orig_bytes[8:])
    assert subprocess.run([str(exe), str(bad_magic), str(tmp_path / "o.bin")], check=False).returncode == 3

    b1_in = tmp_path / "b1.bin"
    pack_twopm_input(
        b1_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"],
        B=1, bin_mask=fx["bin_mask"], cat_groups=fx["cat_groups"],
    )
    assert subprocess.run([str(exe), str(b1_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    trunc_in = tmp_path / "trunc.bin"
    trunc_in.write_bytes(orig_bytes[:-16])
    assert subprocess.run([str(exe), str(trunc_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    bm0_in = tmp_path / "bm0.bin"
    pack_twopm_input(
        bm0_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"],
        B=0, bin_mask=0b1101, cat_groups=fx["cat_groups"],
    )
    assert subprocess.run([str(exe), str(bm0_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_cg_in = tmp_path / "bad_cg.bin"
    pack_twopm_input(
        bad_cg_in, fx["y"], fx["w"], fx["X"], fx["s_start"], fx["s_count"], fx["p_start"], fx["p_count"],
        B=0, bin_mask=fx["bin_mask"], cat_groups=np.array([0, 1, 1, 1], dtype=np.uint8),
    )
    assert subprocess.run([str(exe), str(bad_cg_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    sing_in = tmp_path / "sing.bin"
    pack_twopm_input(
        sing_in, fx["y"], fx["w"], fx["X"],
        np.array([0, 1, 4, 6], dtype=np.uint32), np.array([1, 3, 2, 2], dtype=np.uint32),
        fx["p_start"], fx["p_count"], B=0, bin_mask=fx["bin_mask"], cat_groups=fx["cat_groups"],
    )
    assert subprocess.run([str(exe), str(sing_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    ovf_in = tmp_path / "ovf.bin"
    ovf_hdr = struct.pack("<8sQQQQQQQ", MAGIC_IN, (1 << 62), 12, 1, 2, 0, 1, 0) + b"\x00" * 32
    ovf_in.write_bytes(ovf_hdr + b"\x00" * 128)
    assert subprocess.run([str(exe), str(ovf_in), str(tmp_path / "o.bin")], check=False).returncode == 3

    # Exit 4: direct alias, symlink alias, AND hardlink alias WITHOUT truncating input!
    assert subprocess.run([str(exe), str(valid_in), str(valid_in)], check=False).returncode == 4
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    alias_link = tmp_path / "alias_link.bin"
    if alias_link.exists() or alias_link.is_symlink():
        alias_link.unlink()
    alias_link.symlink_to(valid_in)
    assert subprocess.run([str(exe), str(valid_in), str(alias_link)], check=False).returncode == 4
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    hard_alias = tmp_path / "hard_alias.bin"
    if hard_alias.exists():
        hard_alias.unlink()
    os.link(valid_in, hard_alias)
    assert subprocess.run([str(exe), str(valid_in), str(hard_alias)], check=False).returncode == 4
    assert hashlib.sha256(valid_in.read_bytes()).hexdigest() == orig_sha

    # Exit 5: write failure via RLIMIT_FSIZE=0 (SIGXFSZ ignored) AND ftruncate failure on pipe!
    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    r_fsize = subprocess.run(
        [str(exe), str(valid_in), str(tmp_path / "fsize_out.bin")],
        preexec_fn=_limit_fsize,
        check=False,
    )
    assert r_fsize.returncode == 5, f"{exe.name} RLIMIT_FSIZE=0: expected exit 5, got {r_fsize.returncode}"

    p_pipe = subprocess.Popen([str(exe), str(valid_in), "/dev/fd/1"], stdout=subprocess.PIPE)
    p_pipe.communicate()
    assert p_pipe.returncode == 5, f"{exe.name} pipe ftruncate: expected exit 5, got {p_pipe.returncode}"

    # Exit 6: bounded private input allocation limit (> 256 MiB sparse file, 0 disk blocks)
    huge_sparse = tmp_path / "huge_sparse.bin"
    with huge_sparse.open("wb") as fh:
        fh.truncate(260 * 1024 * 1024)
    r_alloc = subprocess.run([str(exe), str(huge_sparse), str(tmp_path / "o6.bin")], check=False)
    assert r_alloc.returncode == 6, f"{exe.name} >256MiB sparse: expected exit 6, got {r_alloc.returncode}"

    # Exit 7: NaN, +Inf, -Inf, negative y, zero w, all-zero y, all-pos y, bad binary val, mutual-excl violation
    def _violate_mut_excl(d: dict) -> None:
        d["X"][0, 2] = 1.0
        d["X"][0, 3] = 1.0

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
        ("mut_excl_violation", _violate_mut_excl),
    ):
        d_bad = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
        mod_fn(d_bad)
        p_bad = tmp_path / f"bad_{bad_tag}.bin"
        pack_twopm_input(
            p_bad, d_bad["y"], d_bad["w"], d_bad["X"], d_bad["s_start"], d_bad["s_count"],
            d_bad["p_start"], d_bad["p_count"], B=0, bin_mask=d_bad["bin_mask"], cat_groups=d_bad["cat_groups"],
        )
        rc = subprocess.run([str(exe), str(p_bad), str(tmp_path / "o7.bin")], check=False).returncode
        assert rc == 7, f"{exe.name} {bad_tag}: expected exit 7, got {rc}"

    # Exit 8: singular/collinear X, complete separation, AND finite positive-weight negative-dispersion probe!
    d_col = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
    d_col["X"][:, 2] = d_col["X"][:, 0]
    p_col = tmp_path / "collinear.bin"
    pack_twopm_input(
        p_col, d_col["y"], d_col["w"], d_col["X"], d_col["s_start"], d_col["s_count"],
        d_col["p_start"], d_col["p_count"], B=0, bin_mask=0,
    )
    assert subprocess.run([str(exe), str(p_col), str(tmp_path / "o8a.bin")], check=False).returncode == 8

    d_sep = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
    d_sep["y"] = np.where(d_sep["X"][:, 2] > 0.5, 500.0, 0.0)
    p_sep = tmp_path / "separated.bin"
    pack_twopm_input(
        p_sep, d_sep["y"], d_sep["w"], d_sep["X"], d_sep["s_start"], d_sep["s_count"],
        d_sep["p_start"], d_sep["p_count"], B=0, bin_mask=d_sep["bin_mask"], cat_groups=d_sep["cat_groups"],
    )
    assert subprocess.run([str(exe), str(p_sep), str(tmp_path / "o8b.bin")], check=False).returncode == 8

    # Finite, strictly positive-weight regression probe (Astra CRITICAL #2):
    # Scale positive spenders' weights by 1e-5 so normalized w_pos_tot < P -> negative dispersion / NaN link SE!
    d_negphi = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fx.items()}
    d_negphi["w"] = np.where(d_negphi["y"] > 0.0, d_negphi["w"] * 1e-5, d_negphi["w"])
    p_negphi = tmp_path / "neg_dispersion_probe.bin"
    out_negphi = tmp_path / "out_neg_dispersion.bin"
    if out_negphi.exists():
        out_negphi.unlink()
    pack_twopm_input(
        p_negphi, d_negphi["y"], d_negphi["w"], d_negphi["X"], d_negphi["s_start"], d_negphi["s_count"],
        d_negphi["p_start"], d_negphi["p_count"], B=0, bin_mask=d_negphi["bin_mask"], cat_groups=d_negphi["cat_groups"],
    )
    r_negphi = subprocess.run([str(exe), str(p_negphi), str(out_negphi)], check=False)
    assert r_negphi.returncode == 8, f"{exe.name} negative-dispersion probe: expected exit 8, got {r_negphi.returncode}"
    assert not out_negphi.exists(), f"{exe.name} wrote output file despite invalid dispersion/NaN!"
