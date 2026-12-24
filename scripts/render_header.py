#!/usr/bin/env python3
"""Render crisp dark-mode editorial repository banner `assets/header.jpg` (zero badges, zero AI-slop)."""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]


def render_header(out_jpg: pathlib.Path) -> None:
    bench_path = ROOT / "data" / "benchmark_results.json"
    bin_kib = "32.4 KiB Mach-O"
    if bench_path.is_file():
        b = json.loads(bench_path.read_text(encoding="utf-8"))
        bin_kib = f"{b['binary_receipts']['arm64']['bytes'] / 1024.0:.1f} KiB Mach-O"

    fig = plt.figure(figsize=(16.0, 4.8), dpi=150, facecolor="#0B0F17")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B0F17")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 4.8)
    ax.axis("off")

    # Architectural silicon grid
    for gx in np.linspace(0.5, 15.5, 31):
        ax.plot([gx, gx], [0.2, 4.6], color="#131C2E", lw=0.6, zorder=1)
    for gy in np.linspace(0.4, 4.4, 9):
        ax.plot([0.2, 15.8], [gy, gy], color="#131C2E", lw=0.6, zorder=1)

    # Subtle radial glow behind right-hand two-part curves
    yy, xx = np.mgrid[0:4.8:240j, 0:16.0:800j]
    glow1 = np.exp(-((xx - 12.1) ** 2 / 7.2 + (yy - 2.4) ** 2 / 3.0))
    glow2 = np.exp(-((xx - 14.2) ** 2 / 4.8 + (yy - 3.0) ** 2 / 2.2))
    rgba = np.zeros((240, 800, 4), dtype=np.float32)
    rgba[..., 0] = 0.06 * glow1 + 0.95 * 0.14 * glow2
    rgba[..., 1] = 0.72 * 0.17 * glow1 + 0.36 * 0.12 * glow2
    rgba[..., 2] = 0.50 * 0.16 * glow1 + 0.88 * 0.16 * glow2
    rgba[..., 3] = np.clip(0.52 * glow1 + 0.38 * glow2, 0.0, 0.52)
    ax.imshow(rgba, extent=(0.0, 16.0, 0.0, 4.8), origin="lower", aspect="auto", zorder=2)

    # Right-hand schematic: Two-Part Medical Spending Density (Point Mass at Y=0 + Right-Skewed Gamma Tail)
    px0, px1 = 9.55, 15.35
    py0, py1 = 0.85, 4.05
    ax.plot([px0, px1], [py0, py0], color="#334155", lw=1.1, zorder=3)
    ax.plot([px0, px0], [py0, py1], color="#334155", lw=1.1, zorder=3)

    # Part 1 spike at Y = 0 (14.5% zero-spending mass)
    spike_x = px0 + 0.35
    ax.bar([spike_x], [1.65], width=0.28, bottom=py0, color="#F43F5E", alpha=0.88, edgecolor="#FDA4AF", lw=1.0, zorder=5)
    ax.text(spike_x, py0 + 1.78, "Part 1\nPr(Y=0)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#FDA4AF", zorder=6)

    # Part 2 Gamma-Log conditional density curves (Private vs Uninsured vs Fair/Poor Health)
    xg = np.linspace(0.05, 10.0, 400)
    curves = [
        ("Uninsured", 1.35, 1.15, "#F59E0B"),
        ("Private Ins.", 1.55, 2.25, "#38BDF8"),
        ("Fair/Poor Health", 1.75, 3.85, "#10B981"),
    ]
    for lbl, k_shape, theta, col in curves:
        pdf = (xg ** (k_shape - 1.0)) * np.exp(-xg / theta)
        pdf = pdf / np.max(pdf)
        xs = (px0 + 0.80) + (xg / 10.0) * (px1 - (px0 + 0.80))
        ys = py0 + pdf * (py1 - py0 - 0.35) * (0.92 if lbl == "Private Ins." else 0.78 if lbl == "Uninsured" else 0.68)
        ax.plot(xs, ys, color=col, lw=5.0, alpha=0.14, zorder=4)
        ax.plot(xs, ys, color=col, lw=2.1, alpha=0.95, zorder=5)
        ax.fill_between(xs, py0, ys, color=col, alpha=0.08, zorder=3)
        pk_i = int(np.argmax(ys))
        ax.text(xs[pk_i] + 0.15, ys[pk_i] + 0.08, lbl, fontsize=8.0, fontweight="bold", color=col, zorder=6)

    ax.text(
        (px0 + px1) / 2.0,
        py0 - 0.25,
        r"Schematic Illustration: Two-Part Density $Y$  (Part 1 Logit  ×  Part 2 Gamma-Log)",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#64748B",
    )
    ax.text(
        px1,
        py1 + 0.06,
        "Illustrative schematic curves (not empirical KDE)",
        ha="right",
        va="bottom",
        fontsize=7.1,
        style="italic",
        color="#64748B",
        zorder=6,
    )

    # Left-hand typography
    ax.text(
        0.72,
        3.58,
        "RAW APPLE SILICON  •  ARM64 + 128-BIT NEON FP64",
        fontsize=9.2,
        fontweight="bold",
        color="#10B981",
        family="DejaVu Sans Mono",
        zorder=6,
    )
    ax.text(
        0.70,
        2.55,
        "twopm-silicon",
        fontsize=44,
        fontweight="bold",
        color="#F8FAFC",
        family="DejaVu Sans",
        zorder=6,
    )
    ax.text(
        0.72,
        1.78,
        "Two-Part Medical Expenditure Models (Logit + Gamma-Log GLM),",
        fontsize=13.8,
        color="#CBD5E1",
        zorder=6,
    )
    ax.text(
        0.72,
        1.30,
        "Park/Pregibon Diagnostics & Stratified-PSU Rao-Wu Bootstrap",
        fontsize=13.8,
        color="#94A3B8",
        zorder=6,
    )

    pills = [
        (bin_kib, "#10B981"),
        ("Zero libc / libm", "#38BDF8"),
        ("AHRQ MEPS 2024", "#A78BFA"),
        ("B = 500 Rao-Wu PSU", "#F59E0B"),
    ]
    cx = 0.72
    for txt, col in pills:
        ax.text(
            cx,
            0.58,
            txt,
            fontsize=8.6,
            fontweight="bold",
            color=col,
            family="DejaVu Sans Mono",
            bbox=dict(
                boxstyle="round,pad=0.35,rounding_size=0.18",
                facecolor="#111827",
                edgecolor=col,
                linewidth=0.9,
            ),
            zorder=6,
        )
        cx += len(txt) * 0.118 + 0.48

    tmp_png = out_jpg.with_suffix(".tmp.png")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp_png, dpi=150, facecolor="#0B0F17")
    plt.close(fig)

    img = Image.open(tmp_png).convert("RGB")
    img.save(out_jpg, format="JPEG", quality=93, optimize=True)
    tmp_png.unlink()
    print(f"Wrote {out_jpg.relative_to(ROOT)} ({img.size[0]}x{img.size[1]}, {out_jpg.stat().st_size:,} B)")


if __name__ == "__main__":
    render_header(ROOT / "assets" / "header.jpg")
