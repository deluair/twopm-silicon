#!/usr/bin/env python3
"""Interleaved equal-rep benchmark runner + publication-grade dark-mode figure generator.

Produces:
  - `data/benchmark_results.json` (complete binary receipts, live CNTFRQ_EL0, parity matrix,
    --test-math transcendental accuracy, MEPS 2024 Two-Part AMEs/diagnostics, and timings)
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
    if max_rel < 1e-11:
        return "A"
    if max_rel < 1e-8:
        return "B"
    return "C"


def max_rel_err(a: np.ndarray | float, b: np.ndarray | float) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb) / np.maximum(1.0, np.abs(bb))))


def run_bin(exe: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> dict:
    subprocess.run([str(exe), str(in_p), str(out_p)], check=True, stdout=subprocess.DEVNULL)
    return unpack_twopm_output(out_p)


def measure_test_math(tmp_dir: pathlib.Path) -> dict:
    rng = np.random.default_rng(20261224)
    exp_in = np.concatenate([np.linspace(-700.0, 700.0, 2000), rng.uniform(-40.0, 40.0, 2000)])
    ln_in = np.concatenate([10.0 ** np.linspace(-300.0, 300.0, 2000), rng.lognormal(4.0, 4.0, 2000)])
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
    return {
        "n_points": int(len(exp_in)),
        "exp_2d_max_rel": float(np.max(np.abs(e_arm - e_ref) / np.maximum(np.abs(e_ref), 1e-308))),
        "ln_2d_max_rel": float(np.max(np.abs(l_arm - l_ref) / np.maximum(np.abs(l_ref), 1e-308))),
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

    fig = plt.figure(figsize=(16.5, 5.8), dpi=180, facecolor="#0B0F17")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.05], wspace=0.30, left=0.145, right=0.975, top=0.83, bottom=0.14)

    # Suptitle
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
        f"Survey-Weighted Logit + Gamma-Log GLM  |  Modified Park λ = {est['park_lambda']:.3f} (±{est['park_se']:.3f})  |  "
        f"Pregibon Link z = {est['link_b2_z']:.2f}  |  B = 500 Rao-Wu PSU Replicates on Apple Silicon",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#94A3B8",
    )

    # Panel 1: Combined Unconditional AMEs with 95% Rao-Wu PSU Bootstrap CIs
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
    ax1.set_xlim(-14200, 23800)
    for idx, val in enumerate(ames):
        if val >= 0:
            x_txt = rows_sorted[idx]["ame_ci_hi"] + 420
            ha = "left"
        else:
            x_txt = rows_sorted[idx]["ame_ci_lo"] - 420
            ha = "right"
        ax1.text(x_txt, idx, f"${val:+,.0f}", va="center", ha=ha, fontsize=7.6, color="#E2E8F0", fontweight="bold")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: Part 1 (Extensive Odds Logit β1) vs Part 2 (Intensive Gamma-Log β2) Decomposition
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

    offsets = {
        "ins_uninsured": (0.14, 0.14, "Uninsured"),
        "health_fair_poor": (-0.02, -0.17, "Fair/Poor\nHealth"),
        "health_good": (-0.08, 0.14, "Good\nHealth"),
        "chd": (0.04, 0.12, "CHD"),
        "hypertension": (0.04, -0.14, "Hypertension"),
        "diabetes": (-0.38, 0.08, "Diabetes"),
        "female": (-0.02, -0.13, "Female"),
        "ins_public": (-0.64, -0.02, "Public Ins."),
        "pov_low": (-0.12, -0.18, "Low Inc."),
        "pov_poor_near": (-0.62, 0.11, "Poor/Near"),
        "age_10": (-0.18, -0.15, "Age +10y"),
    }
    for r in rows:
        dx, dy, short = offsets[r["name"]]
        ax2.text(r["beta1"] + dx, r["beta2"] + dy, short, fontsize=7.4, color="#E2E8F0", ha="center", va="center", zorder=5)

    ax2.set_xlabel(r"Part 1 Logit $\hat{\beta}_1$ (Extensive Margin: $\Pr(Y>0)$)", fontsize=8.6)
    ax2.set_ylabel(r"Part 2 Gamma-Log $\hat{\beta}_2$ (Intensive Margin: $\mathbb{E}[Y|Y>0]$)", fontsize=8.6)
    ax2.set_title("B. Extensive vs. Intensive Margin (±1.96 SE)", fontsize=10.2, fontweight="bold", color="#F8FAFC", pad=8)
    ax2.set_xlim(-2.45, 1.48)
    ax2.set_ylim(-1.42, 1.32)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # Panel 3: Interleaved Compute-Only Latency (B = 500 Rao-Wu PSU Bootstrap)
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#0F172A")
    b500 = bench["workloads"]["raowu_b500"]["median_ms"]
    arm_kib = bench["binary_receipts"]["arm64"]["bytes"] / 1024.0
    eng_order = [
        ("arm64", f"Raw ARM64\n({arm_kib:.1f} KiB, 0 libc)", "#10B981"),
        ("neon_c", "NEON-C\n(-O3 SIMD)", "#38BDF8"),
        ("python", "Python\n(statsmodels)", "#A78BFA"),
        ("scalar_c", "Scalar C\n(no-vec)", "#F59E0B"),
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
    ax3.set_xticklabels(lbls, fontsize=7.7, color="#E2E8F0")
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
    pack_twopm_input(
        in_b0,
        ds["y"],
        ds["w"],
        ds["X"],
        ds["stratum_psu_start"],
        ds["stratum_psu_count"],
        ds["psu_row_start"],
        ds["psu_row_count"],
        B=0,
        seed=20261224,
        bin_mask=ds["bin_mask"],
    )
    pack_twopm_input(
        in_b500,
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

    # Measure --test-math directly
    math_res = measure_test_math(tmp_dir)

    # Inspect ARM64 disassembly NEON count & binary metadata
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insns = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    neon_2d_cnt = sum(1 for ln in insns if ".2d" in ln)

    # Warmup all 4 engines on B=0
    out_tmp = tmp_dir / "bench_out.bin"
    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        run_bin(exe, in_b0, out_tmp)
    run_statsmodels_oracle(
        ds["y"], ds["w"], ds["X"],
        ds["stratum_psu_start"], ds["stratum_psu_count"],
        ds["psu_row_start"], ds["psu_row_count"],
        B=0, seed=20261224, use_statsmodels_full=True,
    )

    # Equal-rep interleaved benchmarks
    def bench_workload(in_path: pathlib.Path, B: int, reps: int) -> tuple[dict, dict]:
        samples: dict[str, list[float]] = {"arm64": [], "neon_c": [], "scalar_c": [], "python": []}
        last_res: dict[str, dict] = {}
        for _ in range(reps):
            for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)):
                res = run_bin(exe, in_path, tmp_dir / f"bench_out_{name}_{B}.bin")
                samples[name].append(res["compute_ns"] / 1e6)
                last_res[name] = res
            py_res = run_statsmodels_oracle(
                ds["y"], ds["w"], ds["X"],
                ds["stratum_psu_start"], ds["stratum_psu_count"],
                ds["psu_row_start"], ds["psu_row_count"],
                B=B, seed=20261224, use_statsmodels_full=True,
            )
            samples["python"].append(py_res["compute_ns"] / 1e6)
            last_res["python"] = py_res

        med = {k: float(np.median(v)) for k, v in samples.items()}
        summary = {
            "B": B,
            "reps": reps,
            "samples_ms": {k: [round(x, 4) for x in v] for k, v in samples.items()},
            "median_ms": {k: round(v, 4) for k, v in med.items()},
            "speedup_arm64_vs_neon_c": round(med["neon_c"] / med["arm64"], 3),
            "speedup_arm64_vs_scalar_c": round(med["scalar_c"] / med["arm64"], 3),
            "speedup_arm64_vs_python": round(med["python"] / med["arm64"], 3),
        }
        return summary, last_res

    print("Running interleaved B=0 benchmark (reps=5)...")
    w_b0, res_b0 = bench_workload(in_b0, B=0, reps=5)
    print("Running interleaved B=500 Rao-Wu PSU bootstrap benchmark (reps=3)...")
    w_b500, res_b500 = bench_workload(in_b500, B=500, reps=3)

    arm = res_b500["arm64"]
    simd = res_b500["neon_c"]
    sc = res_b500["scalar_c"]
    py = res_b500["python"]

    def compare_pair(a: dict, b: dict) -> dict:
        keys_core = ("beta1", "beta2", "ame")
        keys_boot = ("beta1_se", "beta1_ci_lo", "beta1_ci_hi", "beta2_se", "beta2_ci_lo", "beta2_ci_hi", "ame_se", "ame_ci_lo", "ame_ci_hi")
        keys_diag = ("ll1", "dev2", "phi_hat", "park_alpha", "park_lambda", "park_se", "link_b0", "link_b1", "link_b2", "link_b2_se")
        core_rel = max(max_rel_err(a[k], b[k]) for k in keys_core)
        boot_rel = max(max_rel_err(a[k], b[k]) for k in keys_boot)
        diag_rel = max(max_rel_err(a[k], b[k]) for k in keys_diag)
        overall = max(core_rel, boot_rel, diag_rel)
        return {
            "core_point_max_rel": core_rel,
            "diagnostics_max_rel": diag_rel,
            "bootstrap_b500_max_rel": boot_rel,
            "overall_max_rel": overall,
            "parity_class": parity_class(overall),
        }

    cov_table = []
    for idx, name in enumerate(COVARIATE_NAMES):
        cov_table.append(
            {
                "name": name,
                "is_binary": bool((ds["bin_mask"] >> idx) & 1),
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
        "schema_version": 1,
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
            "link_b0": round(float(arm["link_b0"]), 6),
            "link_b1": round(float(arm["link_b1"]), 6),
            "link_b2": round(float(arm["link_b2"]), 6),
            "link_b2_se": round(float(arm["link_b2_se"]), 6),
            "link_b2_z": round(float(arm["link_b2_z"]), 4),
            "obs_mean_y_usd": round(float(arm["obs_mean_y"]), 2),
            "pred_mean_y_usd": round(float(arm["pred_mean_y"]), 2),
            "obs_pos_rate": round(float(arm["obs_pos_rate"]), 6),
            "obs_pos_mean_y_usd": round(float(arm["obs_pos_mean_y"]), 2),
            "covariate_table": cov_table,
        },
        "parity": {
            "arm64_vs_neon_c": compare_pair(arm, simd),
            "arm64_vs_scalar_c": compare_pair(arm, sc),
            "arm64_vs_statsmodels": compare_pair(arm, py),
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
        f"  B=0   median: ARM64={w_b0['median_ms']['arm64']:.2f} ms, NEON-C={w_b0['median_ms']['neon_c']:.2f} ms, "
        f"Scalar-C={w_b0['median_ms']['scalar_c']:.2f} ms, Python={w_b0['median_ms']['python']:.2f} ms"
    )
    print(
        f"  B=500 median: ARM64={w_b500['median_ms']['arm64']:.2f} ms, NEON-C={w_b500['median_ms']['neon_c']:.2f} ms, "
        f"Scalar-C={w_b500['median_ms']['scalar_c']:.2f} ms, Python={w_b500['median_ms']['python']:.2f} ms"
    )

    render_chart(bench, ROOT / "assets" / "twopm_benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
