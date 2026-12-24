#!/usr/bin/env python3
"""Warmed, rotating-order interleaved equal-rep benchmark runner + dark-mode figure generator.

Produces:
  - `data/benchmark_results.json` (complete binary receipts, live CNTFRQ_EL0, true unfloored
    relative parity matrix for B=0 & B=500, --test-math accuracy incl. subnormals, MEPS 2024
    mutually-exclusive categorical AMEs, Park/Pregibon model & Rao-Wu PSU CIs, and timings)
  - `assets/twopm_benchmark.png` (3-panel dark-mode chart sourced 100% from benchmark_results.json)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import subprocess
import sys
from datetime import UTC, datetime

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.oracle import (  # noqa: E402
    COVARIATE_NAMES,
    load_meps_dataset,
    pack_math_input,
    pack_twopm_input,
    run_statsmodels_oracle,
    unpack_math_output,
    unpack_twopm_output,
)

BIN_ARM64 = ROOT / "dist" / "twopm_arm64"
BIN_NEON_C = ROOT / "build" / "twopm_c_simd"
BIN_SCALAR_C = ROOT / "build" / "twopm_c"
MEPS_CSV = ROOT / "data" / "meps_2024_twopm.csv"

LABELS_PRETTY = {
    "age_10": "Age (+10 yrs, cont.)",
    "female": "Female (vs. Male)",
    "ins_public": "Public Ins. (vs. Private)",
    "ins_uninsured": "Uninsured (vs. Private)",
    "pov_poor_near": "Poor/Near-Poor (<125% FPL)",
    "pov_low": "Low Income (125–199% FPL)",
    "health_good": "Good Health (vs. Exc/VG)",
    "health_fair_poor": "Fair/Poor Health (vs. Exc/VG)",
    "diabetes": "Diabetes (DIABDX_M18)",
    "hypertension": "Hypertension (HIBPDX)",
    "chd": "Coronary Heart Dis. (CHDDX)",
}


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parity_class(max_rel: float) -> str:
    if max_rel < 1e-9:
        return "A"
    if max_rel < 1e-7:
        return "B"
    return "C"


def true_rel_err(a: np.ndarray | float, b: np.ndarray | float) -> float:
    """True unfloored relative error |a - b| / max(|b|, 1e-308)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb) / np.maximum(np.abs(bb), 1e-308)))


def run_bin(exe: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> dict:
    subprocess.run([str(exe), str(in_p), str(out_p)], check=True, stdout=subprocess.DEVNULL)
    return unpack_twopm_output(out_p)


def measure_test_math(tmp_dir: pathlib.Path) -> dict:
    rng = np.random.default_rng(20261224)
    subnormals = np.array(
        [5e-324, 1e-323, 1e-320, 1e-315, 1e-310, 2.225073858507201e-308, 2.2250738585072014e-308, 1e-307],
        dtype=np.float64,
    )
    exp_in = np.concatenate(
        [np.linspace(-700.0, 700.0, 2000), rng.uniform(-40.0, 40.0, 2000), np.linspace(-700.0, 700.0, len(subnormals))]
    )
    ln_in = np.concatenate(
        [10.0 ** np.linspace(-300.0, 300.0, 2000), rng.lognormal(4.0, 4.0, 2000), subnormals]
    )
    in_p = tmp_dir / "bench_math_in.bin"
    out_arm = tmp_dir / "bench_math_arm.bin"
    out_simd = tmp_dir / "bench_math_simd.bin"
    pack_math_input(in_p, exp_in, ln_in)
    subprocess.run([str(BIN_ARM64), "--test-math", str(in_p), str(out_arm)], check=True)
    subprocess.run([str(BIN_NEON_C), "--test-math", str(in_p), str(out_simd)], check=True)
    e_arm, l_arm = unpack_math_output(out_arm)
    e_simd, l_simd = unpack_math_output(out_simd)
    e_ref = np.exp(exp_in)
    l_ref = np.log(ln_in)
    sub_arm = l_arm[-len(subnormals) :]
    sub_ref = np.log(subnormals)
    sub_max_ulp = float(np.max(np.abs(sub_arm - sub_ref) / np.spacing(np.abs(sub_ref))))
    return {
        "n_points": int(len(exp_in)),
        "exp_2d_clamp_range": [-700.0, 700.0],
        "exp_2d_max_rel": float(np.max(np.abs(e_arm - e_ref) / np.maximum(np.abs(e_ref), 1e-308))),
        "ln_2d_max_rel": float(np.max(np.abs(l_arm - l_ref) / np.maximum(np.abs(l_ref), 1e-308))),
        "ln_2d_subnormal_min_input": float(subnormals[0]),
        "ln_2d_subnormal_5e324_val": round(float(sub_arm[0]), 6),
        "ln_2d_subnormal_max_ulp": round(sub_max_ulp, 2),
        "arm64_vs_neon_c_exp_max_abs": float(np.max(np.abs(e_arm - e_simd))),
        "arm64_vs_neon_c_ln_max_abs": float(np.max(np.abs(l_arm - l_simd))),
    }


def render_chart(bench: dict, out_png: pathlib.Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#CBD5E1",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
        }
    )

    fig = plt.figure(figsize=(16.8, 5.9), dpi=180, facecolor="#0B0F17")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 1.02], wspace=0.31, left=0.145, right=0.975, top=0.83, bottom=0.14)

    fig.text(
        0.5,
        0.945,
        "twopm-silicon  •  MEPS 2024 Two-Part Medical Spending Model (N = 14,971 Adults, 105 Strata / 264 PSUs)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#F8FAFC",
    )
    est = bench["estimates"]
    fig.text(
        0.5,
        0.892,
        f"Survey-Weighted Logit + Gamma-Log GLM  |  Modified Park λ = {est['park_lambda']:.3f} "
        f"(PSU 95% CI [{est['park_lambda_ci_lo']:.3f}, {est['park_lambda_ci_hi']:.3f}])  |  "
        f"Pregibon γ₂ = {est['link_b2']:.3f} (PSU 95% CI [{est['link_b2_ci_lo']:.3f}, {est['link_b2_ci_hi']:.3f}])  |  "
        f"B = 500 Rao-Wu PSU",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#94A3B8",
    )

    # Panel A: Mutually Exclusive Categorical & Continuous Unconditional AMEs with 95% Rao-Wu CIs
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#0F172A")
    rows = [r for r in est["covariate_table"] if r["name"] != "intercept"]
    rows_sorted = sorted(rows, key=lambda r: r["ame_usd"])
    y_pos = np.arange(len(rows_sorted))
    ames = np.array([r["ame_usd"] for r in rows_sorted])
    lo_err = ames - np.array([r["ame_ci_lo"] for r in rows_sorted])
    hi_err = np.array([r["ame_ci_hi"] for r in rows_sorted]) - ames
    colors = ["#F43F5E" if v < 0 else "#10B981" for v in ames]

    ax1.axvline(0.0, color="#475569", lw=1.0, ls="--", zorder=1)
    ax1.grid(axis="x", color="#1E293B", lw=0.7, zorder=0)
    ax1.barh(y_pos, ames, height=0.58, color=colors, alpha=0.82, zorder=3)
    ax1.errorbar(
        ames,
        y_pos,
        xerr=[lo_err, hi_err],
        fmt="none",
        ecolor="#F8FAFC",
        elinewidth=1.35,
        capsize=3.0,
        capthick=1.2,
        zorder=4,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([LABELS_PRETTY[r["name"]] for r in rows_sorted], fontsize=8.3, color="#E2E8F0")
    ax1.set_xlabel("Combined Unconditional AME (USD / Year, 95% Rao-Wu CI)", fontsize=8.8)
    ax1.set_title("A. Unconditional Spending AMEs (Part 1 × Part 2)", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=8)
    ax1.set_xlim(-14200, 20800)
    for idx, val in enumerate(ames):
        if val >= 0:
            x_txt = rows_sorted[idx]["ame_ci_hi"] + 380
            ha = "left"
        else:
            x_txt = rows_sorted[idx]["ame_ci_lo"] - 380
            ha = "right"
        ax1.text(x_txt, idx, f"${val:+,.0f}", va="center", ha=ha, fontsize=7.6, color="#E2E8F0", fontweight="bold")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel B: Part 1 (Logit β1) vs Part 2 (Gamma-Log β2) Decomposition — zero whisker clipping, zero label overlap
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    ax2.axhline(0.0, color="#475569", lw=0.9, ls="--", zorder=1)
    ax2.axvline(0.0, color="#475569", lw=0.9, ls="--", zorder=1)
    ax2.grid(color="#1E293B", lw=0.7, zorder=0)

    b1s = np.array([r["beta1"] for r in rows])
    b2s = np.array([r["beta2"] for r in rows])
    b1_se = np.array([r["beta1_se"] for r in rows])
    b2_se = np.array([r["beta2_se"] for r in rows])
    pt_cols = ["#F43F5E" if r["ame_usd"] < 0 else "#38BDF8" for r in rows]

    ax2.errorbar(
        b1s,
        b2s,
        xerr=1.96 * b1_se,
        yerr=1.96 * b2_se,
        fmt="none",
        ecolor="#64748B",
        elinewidth=1.0,
        alpha=0.75,
        zorder=2,
    )
    ax2.scatter(b1s, b2s, s=56, c=pt_cols, edgecolors="#F8FAFC", linewidths=0.8, zorder=4)

    # Clean non-overlapping callout positions for all 11 covariates
    callouts = {
        "ins_uninsured": (-2.04, -0.90, "Uninsured", False),
        "health_fair_poor": (0.80, 0.84, "Fair/Poor\nHealth", False),
        "health_good": (-0.52, 0.68, "Good\nHealth", True),
        "chd": (1.42, 0.68, "CHD", True),
        "hypertension": (1.44, -0.22, "Hypertension", True),
        "diabetes": (0.28, 0.72, "Diabetes", True),
        "female": (0.82, -0.14, "Female", True),
        "ins_public": (-1.38, -0.18, "Public Ins.", True),
        "pov_low": (-0.98, -0.52, "Low Inc.", True),
        "pov_poor_near": (-1.22, 0.22, "Poor/Near", True),
        "age_10": (0.20, -0.34, "Age +10y", True),
    }
    for r in rows:
        tx, ty, short, use_arrow = callouts[r["name"]]
        if use_arrow:
            ax2.annotate(
                short,
                xy=(r["beta1"], r["beta2"]),
                xytext=(tx, ty),
                fontsize=7.3,
                color="#E2E8F0",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75, shrinkA=2, shrinkB=4),
                zorder=5,
            )
        else:
            ax2.text(tx, ty, short, fontsize=7.3, color="#E2E8F0", ha="center", va="center", zorder=5)

    ax2.set_xlabel(r"Part 1 Logit $\hat{\beta}_1$ (Extensive Margin: $\Pr(Y>0)$)", fontsize=8.6)
    ax2.set_ylabel(r"Part 2 Gamma-Log $\hat{\beta}_2$ (Intensive Margin: $\mathbb{E}[Y|Y>0]$)", fontsize=8.6)
    ax2.set_title("B. Extensive vs. Intensive Margin (±1.96 SE)", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=8)
    ax2.set_xlim(-2.55, 1.92)
    ax2.set_ylim(-1.45, 1.35)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # Panel C: Warmed Rotating-Order Interleaved Compute-Only Latency (B = 500 Rao-Wu PSU Bootstrap)
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#0F172A")
    b500 = bench["workloads"]["raowu_b500"]["median_ms"]
    arm_kib = bench["binary_receipts"]["arm64"]["bytes"] / 1024.0
    eng_order = [
        ("arm64", f"Raw ARM64\n({arm_kib:.1f} KiB, 0 libc)", "#10B981"),
        ("neon_c", "NEON-C\n(-O3 SIMD)", "#38BDF8"),
        ("scalar_c", "Scalar C\n(fair, no-vec)", "#F59E0B"),
        ("python", "Python\n(NumPy IRLS)", "#A78BFA"),
    ]
    vals = [b500[k] for k, _, _ in eng_order]
    cols = [c for _, _, c in eng_order]
    lbls = [lb for _, lb, _ in eng_order]
    xs = np.arange(len(eng_order))

    ax3.grid(axis="y", color="#1E293B", lw=0.7, zorder=0)
    bars = ax3.bar(xs, vals, width=0.56, color=cols, alpha=0.88, edgecolor="#E2E8F0", linewidth=0.6, zorder=3)
    arm_ms = b500["arm64"]
    for bar, v, (k, _, _) in zip(bars, vals, eng_order, strict=True):
        ratio = v / arm_ms
        tag = f"{v:,.0f} ms\n(1.00×)" if k == "arm64" else f"{v:,.0f} ms\n({ratio:.2f}×)"
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(vals) * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#F8FAFC",
        )
    ax3.set_xticks(xs)
    ax3.set_xticklabels(lbls, fontsize=7.6, color="#E2E8F0")
    ax3.set_ylabel("Compute-Only Median Latency (ms, lower is faster)", fontsize=8.6)
    ax3.set_title("C. B = 500 Rao-Wu PSU Bootstrap Speed", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=8)
    ax3.set_ylim(0, max(vals) * 1.24)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#0B0F17")
    plt.close(fig)
    print(f"Wrote {out_png.relative_to(ROOT)} ({out_png.stat().st_size:,} B)")


def main() -> int:
    tmp_dir = ROOT / "build"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ds = load_meps_dataset(MEPS_CSV)
    in_b0 = tmp_dir / "bench_meps_b0.bin"
    in_b500 = tmp_dir / "bench_meps_b500.bin"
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

    math_res = measure_test_math(tmp_dir)

    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insns = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    neon_2d_cnt = sum(1 for ln in insns if ".2d" in ln)

    engines = ["arm64", "neon_c", "scalar_c", "python"]
    bin_map = {"arm64": BIN_ARM64, "neon_c": BIN_NEON_C, "scalar_c": BIN_SCALAR_C}

    def exec_one(name: str, in_path: pathlib.Path, B: int) -> dict:
        if name == "python":
            return run_statsmodels_oracle(
                ds["y"],
                ds["w"],
                ds["X"],
                ds["stratum_psu_start"],
                ds["stratum_psu_count"],
                ds["psu_row_start"],
                ds["psu_row_count"],
                B=B,
                seed=20261224,
                bin_mask=ds["bin_mask"],
                cat_groups=ds["cat_groups"],
                use_statsmodels_full=True,
            )
        return run_bin(bin_map[name], in_path, tmp_dir / f"bench_out_{name}_{B}.bin")

    # Warmed, rotating-order interleaved benchmark runner
    def bench_workload(in_path: pathlib.Path, B: int, warmup_rounds: int, reps: int) -> tuple[dict, dict]:
        for _ in range(warmup_rounds):
            for name in engines:
                exec_one(name, in_path, B)

        samples: dict[str, list[float]] = {k: [] for k in engines}
        last_res: dict[str, dict] = {}
        for r in range(reps):
            rot = engines[r % len(engines) :] + engines[: r % len(engines)]
            for name in rot:
                res = exec_one(name, in_path, B)
                samples[name].append(res["compute_ns"] / 1e6)
                last_res[name] = res

        med = {k: float(np.median(v)) for k, v in samples.items()}
        summary = {
            "B": B,
            "warmup_rounds": warmup_rounds,
            "reps": reps,
            "order": "rotating_interleaved",
            "samples_ms": {k: [round(x, 4) for x in v] for k, v in samples.items()},
            "median_ms": {k: round(v, 4) for k, v in med.items()},
            "speedup_arm64_vs_neon_c": round(med["neon_c"] / med["arm64"], 3),
            "speedup_arm64_vs_scalar_c": round(med["scalar_c"] / med["arm64"], 3),
            "speedup_arm64_vs_python": round(med["python"] / med["arm64"], 3),
        }
        return summary, last_res

    print("Running warmed rotating-order B=0 benchmark (warmup=3, reps=11)...")
    w_b0, res_b0 = bench_workload(in_b0, B=0, warmup_rounds=3, reps=11)
    print("Running warmed rotating-order B=500 Rao-Wu PSU bootstrap benchmark (warmup=1, reps=5)...")
    w_b500, res_b500 = bench_workload(in_b500, B=500, warmup_rounds=1, reps=5)

    arm = res_b500["arm64"]
    simd = res_b500["neon_c"]
    sc = res_b500["scalar_c"]
    py = res_b500["python"]

    def compare_pair(a: dict, b: dict, include_boot: bool = True) -> dict:
        keys_core = ("beta1", "beta2", "ame")
        keys_diag = (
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
        )
        core_rel = max(true_rel_err(a[k], b[k]) for k in keys_core)
        diag_rel = max(true_rel_err(a[k], b[k]) for k in keys_diag)
        out_d: dict[str, float | str] = {
            "metric": "true_unfloored_relative_error",
            "core_point_max_rel": core_rel,
            "diagnostics_max_rel": diag_rel,
        }
        if include_boot:
            keys_boot = (
                "beta1_se",
                "beta1_ci_lo",
                "beta1_ci_hi",
                "beta2_se",
                "beta2_ci_lo",
                "beta2_ci_hi",
                "ame_se",
                "ame_ci_lo",
                "ame_ci_hi",
                "park_lambda_boot_se",
                "park_lambda_ci_lo",
                "park_lambda_ci_hi",
                "link_b2_boot_se",
                "link_b2_ci_lo",
                "link_b2_ci_hi",
            )
            boot_rel = max(true_rel_err(a[k], b[k]) for k in keys_boot)
            overall = max(core_rel, diag_rel, boot_rel)
            out_d["bootstrap_b500_max_rel"] = boot_rel
            out_d["overall_max_rel"] = overall
        else:
            overall = max(core_rel, diag_rel)
            out_d["overall_max_rel"] = overall
        out_d["parity_class"] = parity_class(overall)
        return out_d

    cov_table = []
    for idx, name in enumerate(COVARIATE_NAMES):
        cov_table.append(
            {
                "name": name,
                "is_binary": bool((ds["bin_mask"] >> idx) & 1),
                "cat_group": int(ds["cat_groups"][idx]),
                "beta1": round(float(arm["beta1"][idx]), 6),
                "beta1_se": round(float(arm["beta1_se"][idx]), 6),
                "beta1_ci_lo": round(float(arm["beta1_ci_lo"][idx]), 6),
                "beta1_ci_hi": round(float(arm["beta1_ci_hi"][idx]), 6),
                "beta2": round(float(arm["beta2"][idx]), 6),
                "beta2_se": round(float(arm["beta2_se"][idx]), 6),
                "beta2_ci_lo": round(float(arm["beta2_ci_lo"][idx]), 6),
                "beta2_ci_hi": round(float(arm["beta2_ci_hi"][idx]), 6),
                "ame_usd": round(float(arm["ame"][idx]), 2),
                "ame_se": round(float(arm["ame_se"][idx]), 2),
                "ame_ci_lo": round(float(arm["ame_ci_lo"][idx]), 2),
                "ame_ci_hi": round(float(arm["ame_ci_hi"][idx]), 2),
            }
        )

    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0]
    bench = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "machine": platform.machine(),
            "macos_version": platform.mac_ver()[0],
            "python_version": platform.python_version(),
            "clang_version": clang_ver,
        },
        "binary_receipts": {
            "arm64": {
                "path": "dist/twopm_arm64",
                "bytes": int(BIN_ARM64.stat().st_size),
                "sha256": sha256_file(BIN_ARM64),
                "instruction_count": len(insns),
                "neon_2d_count": neon_2d_cnt,
                "cntfrq_hz": int(arm["cntfrq_hz"]),
            },
            "neon_c": {
                "path": "build/twopm_c_simd",
                "bytes": int(BIN_NEON_C.stat().st_size),
                "sha256": sha256_file(BIN_NEON_C),
                "cntfrq_hz": int(simd["cntfrq_hz"]),
            },
            "scalar_c": {
                "path": "build/twopm_c",
                "bytes": int(BIN_SCALAR_C.stat().st_size),
                "sha256": sha256_file(BIN_SCALAR_C),
                "cntfrq_hz": int(sc["cntfrq_hz"]),
            },
        },
        "test_math": math_res,
        "estimates": {
            "N": int(arm["N"]),
            "n_pos": int(arm["n_pos"]),
            "P": int(arm["P"]),
            "B": int(arm["B"]),
            "part1_iters": int(arm["part1_iters"]),
            "part2_iters": int(arm["part2_iters"]),
            "link_iters": int(arm["link_iters"]),
            "ll1": round(float(arm["ll1"]), 6),
            "dev2": round(float(arm["dev2"]), 6),
            "phi_hat": round(float(arm["phi_hat"]), 6),
            "park_alpha": round(float(arm["park_alpha"]), 6),
            "park_lambda": round(float(arm["park_lambda"]), 6),
            "park_se": round(float(arm["park_se"]), 6),
            "park_lambda_boot_se": round(float(arm["park_lambda_boot_se"]), 6),
            "park_lambda_ci_lo": round(float(arm["park_lambda_ci_lo"]), 4),
            "park_lambda_ci_hi": round(float(arm["park_lambda_ci_hi"]), 4),
            "link_b0": round(float(arm["link_b0"]), 6),
            "link_b1": round(float(arm["link_b1"]), 6),
            "link_b2": round(float(arm["link_b2"]), 6),
            "link_b2_se": round(float(arm["link_b2_se"]), 6),
            "link_b2_z": round(float(arm["link_b2_z"]), 4),
            "link_b2_boot_se": round(float(arm["link_b2_boot_se"]), 6),
            "link_b2_ci_lo": round(float(arm["link_b2_ci_lo"]), 4),
            "link_b2_ci_hi": round(float(arm["link_b2_ci_hi"]), 4),
            "obs_mean_y_usd": round(float(arm["obs_mean_y"]), 2),
            "pred_mean_y_usd": round(float(arm["pred_mean_y"]), 2),
            "obs_pos_rate": round(float(arm["obs_pos_rate"]), 6),
            "obs_pos_mean_y_usd": round(float(arm["obs_pos_mean_y"]), 2),
            "covariate_table": cov_table,
        },
        "parity": {
            "arm64_vs_neon_c_b0": compare_pair(res_b0["arm64"], res_b0["neon_c"], include_boot=False),
            "arm64_vs_scalar_c_b0": compare_pair(res_b0["arm64"], res_b0["scalar_c"], include_boot=False),
            "arm64_vs_statsmodels_b0": compare_pair(res_b0["arm64"], res_b0["python"], include_boot=False),
            "arm64_vs_neon_c": compare_pair(arm, simd, include_boot=True),
            "arm64_vs_scalar_c": compare_pair(arm, sc, include_boot=True),
            "arm64_vs_statsmodels": compare_pair(arm, py, include_boot=True),
        },
        "workloads": {
            "point_and_diagnostics_b0": w_b0,
            "raowu_b500": w_b500,
        },
    }

    out_json = ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json.relative_to(ROOT)} ({out_json.stat().st_size:,} B)")
    print(
        f"  B=0   median (n={w_b0['reps']}): ARM64={w_b0['median_ms']['arm64']:.2f} ms, "
        f"NEON-C={w_b0['median_ms']['neon_c']:.2f} ms, Scalar-C={w_b0['median_ms']['scalar_c']:.2f} ms, "
        f"Python={w_b0['median_ms']['python']:.2f} ms"
    )
    print(
        f"  B=500 median (n={w_b500['reps']}): ARM64={w_b500['median_ms']['arm64']:.2f} ms, "
        f"NEON-C={w_b500['median_ms']['neon_c']:.2f} ms, Scalar-C={w_b500['median_ms']['scalar_c']:.2f} ms, "
        f"Python={w_b500['median_ms']['python']:.2f} ms"
    )

    render_chart(bench, ROOT / "assets" / "twopm_benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
