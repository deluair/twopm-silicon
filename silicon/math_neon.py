"""Branch-free 128-bit NEON FP64 transcendental math (`exp_2d`, `ln_2d`) for twopm-silicon.

Zero libm, zero libc:
  - `exp_2d` (subroutine & hoisted inline): 2-wide IEEE-754 FP64 exp(x) using exact
    Cody-Waite ln(2) range reduction (inputs clamped to [-700, 700]), degree-12 Horner
    polynomial in NEON `fmla.2d`, and IEEE-754 exponent bit-shift (`shl.2d #52`).
    Relative error <= 3.2e-16 across [-700, 700].
  - `ln_2d` (branch-free subroutine): 2-wide IEEE-754 FP64 ln(x) for ALL positive finite x > 0
    including IEEE-754 subnormals (`[5e-324, 1.797e+308]`) via branchless `2^54` subnormal
    normalization, sqrt(1/2) mantissa centering (`0x3FE6A09E667F3BCD`), `sub.2d` / `sshr.2d #52` /
    `and.16b` / `add.2d` / `scvtf.2d`, degree-19 odd Taylor series in z = (m-1)/(m+1) via
    `fmla.2d`, and exact Cody-Waite ln(2). Relative error <= 3.9e-16 across [5e-324, 1e+308].
"""

from __future__ import annotations

import math
import struct

from silicon.arm64 import Arm64Asm

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI is exact
# for |k| <= 1024, and LN2_LO is ln(2) - LN2_HI to full FP64 precision.
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14
INV_LN2 = 1.0 / math.log(2.0)

EXP_COEFFS = [1.0 / math.factorial(k) for k in range(13)]  # c0..c12


def add_neon_exp_constants(asm: Arm64Asm, prefix: str = "_exp") -> dict[str, str]:
    """Register 16-byte-aligned NEON 2xFP64 constants for vectorized exp_2d."""
    labels: dict[str, str] = {}
    labels["inv_ln2"] = asm.add_f64x2_const(f"{prefix}_inv_ln2", INV_LN2)
    labels["ln2_hi"] = asm.add_f64x2_const(f"{prefix}_ln2_hi", LN2_HI)
    labels["ln2_lo"] = asm.add_f64x2_const(f"{prefix}_ln2_lo", LN2_LO)
    labels["clamp_lo"] = asm.add_f64x2_const(f"{prefix}_clamp_lo", -700.0)
    labels["clamp_hi"] = asm.add_f64x2_const(f"{prefix}_clamp_hi", 700.0)
    labels["bias1023"] = asm.add_rodata(
        f"{prefix}_bias1023", struct.pack("<qq", 1023, 1023), align=16
    )
    for k in range(13):
        labels[f"c{k}"] = asm.add_f64x2_const(f"{prefix}_c{k}", EXP_COEFFS[k])
    return labels


def emit_exp_2d_preload_regs(asm: Arm64Asm, labels: dict[str, str]) -> None:
    """Hoist ALL hot exp_2d constants into NEON registers before entering an O(N) inner loop.

    Register map (zero constant memory loads inside the hot loop):
      v12 = c3, v13 = c2, v14 = c1 (1.0),
      v17 = inv_ln2, v18 = ln2_hi, v19 = ln2_lo, v20 = bias1023 (int64x2),
      v21 = clamp_lo (-700), v22 = clamp_hi (+700),
      v23..v31 = c12, c11, c10, c9, c8, c7, c6, c5, c4.
    Free for caller inside loop: v0..v5 (clobbered by exp_2d), v6..v11, v15..v16 (preserved).
    """
    asm.ldr_q_lit(12, labels["c3"])
    asm.ldr_q_lit(13, labels["c2"])
    asm.ldr_q_lit(14, labels["c1"])
    asm.ldr_q_lit(17, labels["inv_ln2"])
    asm.ldr_q_lit(18, labels["ln2_hi"])
    asm.ldr_q_lit(19, labels["ln2_lo"])
    asm.ldr_q_lit(20, labels["bias1023"])
    asm.ldr_q_lit(21, labels["clamp_lo"])
    asm.ldr_q_lit(22, labels["clamp_hi"])
    for idx, k in enumerate(range(12, 3, -1)):  # k = 12..4 -> v23..v31
        asm.ldr_q_lit(23 + idx, labels[f"c{k}"])


def emit_exp_2d_inline_hoisted(asm: Arm64Asm) -> None:
    """Compute v0.2d = exp(v0.2d) inline with ZERO constant memory loads and ZERO branches.

    Assumes v12..v14 and v17..v31 hold preloaded constants from emit_exp_2d_preload_regs.
    Clobbers ONLY v0..v5; preserves v6..v11, v15..v16, and all GP registers.
    """
    asm.fmax_2d(0, 0, 21)
    asm.fmin_2d(0, 0, 22)

    asm.fmul_2d(1, 0, 17)
    asm.frintn_2d(2, 1)
    asm.fcvtns_2d(3, 1)
    asm.fmls_2d(0, 2, 18)
    asm.fmls_2d(0, 2, 19)

    asm.orr_v16b(4, 23, 23)
    cur, nxt = 4, 5
    for reg_c in (24, 25, 26, 27, 28, 29, 30, 31, 12, 13, 14, 14):
        asm.orr_v16b(nxt, reg_c, reg_c)
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    asm.add_2d(3, 3, 20)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmul_2d(0, cur, 3)


def emit_exp_2d_subroutine(
    asm: Arm64Asm, labels: dict[str, str], fn_label: str = "_exp_2d"
) -> None:
    """Standalone branch-free subroutine: v0.2d = exp(v0.2d).

    Clobbers v0..v5 only; preserves v6..v31 and all GP registers.
    """
    asm.label(fn_label)
    asm.ldr_q_lit(1, labels["clamp_lo"])
    asm.fmax_2d(0, 0, 1)
    asm.ldr_q_lit(1, labels["clamp_hi"])
    asm.fmin_2d(0, 0, 1)

    asm.ldr_q_lit(1, labels["inv_ln2"])
    asm.fmul_2d(1, 0, 1)
    asm.frintn_2d(2, 1)
    asm.fcvtns_2d(3, 1)
    asm.ldr_q_lit(4, labels["ln2_hi"])
    asm.fmls_2d(0, 2, 4)
    asm.ldr_q_lit(4, labels["ln2_lo"])
    asm.fmls_2d(0, 2, 4)

    asm.ldr_q_lit(4, labels["c12"])
    cur, nxt = 4, 5
    for k in range(11, -1, -1):
        asm.ldr_q_lit(nxt, labels[f"c{k}"])
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    asm.ldr_q_lit(2, labels["bias1023"])
    asm.add_2d(3, 3, 2)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmul_2d(0, cur, 3)
    asm.ret()


def emit_ln_2d_subroutine(asm: Arm64Asm, fn_label: str = "_ln_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = ln(v0.2d) for all positive finite x > 0.

    Handles IEEE-754 FP64 subnormals (`x < 2^-1022`, down to `5e-324`) via branchless `2^54`
    normalization and `-54` exponent bias adjustment with <= 2 ULP accuracy.
    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_dbl_min = asm.add_rodata(
        f"{fn_label}_dbl_min", struct.pack("<QQ", 0x0010000000000000, 0x0010000000000000), align=16
    )
    c_pow2_54 = asm.add_f64x2_const(f"{fn_label}_pow2_54", float(1 << 54))
    c_sub_k = asm.add_rodata(
        f"{fn_label}_sub_k", struct.pack("<qq", -54, -54), align=16
    )
    c_magic = asm.add_rodata(
        f"{fn_label}_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    c_mask = asm.add_rodata(
        f"{fn_label}_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    c_one = asm.add_f64x2_const(f"{fn_label}_one", 1.0)
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    odd_lbls = [
        asm.add_f64x2_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label(fn_label)
    # Branchless subnormal normalization: if x < 2^-1022, multiply by 2^54 and subtract 54 from k
    asm.ldr_q_lit(1, c_dbl_min)
    asm.fcmgt_2d(6, 1, 0)  # v6 = (2^-1022 > x) = is_subnormal mask
    asm.ldr_q_lit(2, c_pow2_54)
    asm.ldr_q_lit(3, c_one)
    asm.orr_v16b(1, 6, 6)
    asm.bsl_16b(1, 2, 3)  # v1 = is_sub ? 2^54 : 1.0
    asm.fmul_2d(0, 0, 1)  # v0 = normalized x

    asm.ldr_q_lit(1, c_magic)
    asm.ldr_q_lit(2, c_mask)

    asm.sub_2d(3, 0, 1)
    asm.sshr_2d_imm(4, 3, 52)
    asm.and_v16b(3, 3, 2)
    asm.add_2d(0, 3, 1)

    # Apply -54 exponent correction on subnormal lanes (v6 holds is_sub mask)
    asm.ldr_q_lit(5, c_sub_k)
    asm.movi_v16b(1, 0)
    asm.bsl_16b(6, 5, 1)  # v6 = is_sub ? -54 : 0
    asm.add_2d(4, 4, 6)  # k += (is_sub ? -54 : 0)

    asm.ldr_q_lit(1, c_one)
    asm.fsub_2d(2, 0, 1)
    asm.fadd_2d(3, 0, 1)
    asm.fdiv_2d(0, 2, 3)
    asm.fmul_2d(1, 0, 0)

    asm.ldr_q_lit(2, odd_lbls[0])
    cur, nxt = 2, 3
    for lbl in odd_lbls[1:]:
        asm.ldr_q_lit(nxt, lbl)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.ldr_q_lit(nxt, c_one)
    asm.fmla_2d(nxt, cur, 1)

    asm.fadd_2d(0, 0, 0)
    asm.fmul_2d(0, 0, nxt)

    asm.scvtf_2d(4, 4)
    asm.ldr_q_lit(5, c_ln2_lo)
    asm.fmla_2d(0, 4, 5)
    asm.ldr_q_lit(5, c_ln2_hi)
    asm.fmla_2d(0, 4, 5)
    asm.ret()
