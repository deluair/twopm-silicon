#!/usr/bin/env python3
"""Raw Python-emitted Apple Silicon ARM64+NEON Mach-O builder for `dist/twopm_arm64`.

Zero C compiler, zero assembler, zero linker, zero libc/libm imports:
emits raw 32-bit little-endian AArch64+NEON machine-code bytes wrapped in a
self-signed 64-bit Mach-O executable with inline SHA-256 LC_CODE_SIGNATURE.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import SP, Arm64Asm  # noqa: E402
from silicon.kernels_neon import (  # noqa: E402
    emit_build_weighted_xtx,
    emit_cholesky_factor,
    emit_cholesky_solve,
    emit_compute_ames,
    emit_compute_eta,
    emit_compute_grad,
    emit_compute_park,
    emit_eval_gamma_dev_and_r,
    emit_eval_logit_ll_and_p,
    emit_fit_gamma_log_irls,
    emit_fit_logit_irls,
    emit_heapsort_and_summarize_boot,
)
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.math_neon import (  # noqa: E402
    add_neon_exp_constants,
    emit_exp_2d_inline_hoisted,
    emit_exp_2d_preload_regs,
    emit_exp_2d_subroutine,
    emit_ln_2d_subroutine,
)
from silicon.runtime_helpers import (  # noqa: E402
    emit_exit,
    emit_mmap_anon,
    emit_open_read_private_subroutine,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_streq_subroutine,
    emit_write_file_no_alias_subroutine,
    emit_write_literal,
)

# Magic constants
MAGIC_IN = 0x32304E494D505754  # "TWPMIN02"
MAGIC_OUT = 0x3230544F4D505754  # "TWPMOT02"
MAGIC_MATH_IN = 0x3148544D4D505754  # "TWPMMTH1"
MAGIC_MATH_OT = 0x314F544D4D505754  # "TWPMMTO1"

# Workspace Control Struct offsets (from callee-saved x19)
WS_IN_PTR = 0x00
WS_IN_SIZE = 0x08
WS_IN_DEV = 0x10
WS_IN_INO = 0x18
WS_OUT_PATH = 0x20
WS_N = 0x28
WS_P = 0x30
WS_H = 0x38
WS_G = 0x40
WS_B = 0x48
WS_SEED = 0x50
WS_BIN_MASK = 0x58
WS_N_PAD = 0x60
WS_N_POS = 0x68
WS_S_START = 0x70
WS_S_COUNT = 0x78
WS_P_START = 0x80
WS_P_COUNT = 0x88
WS_Y_IN = 0x90
WS_W_IN = 0x98
WS_X_IN = 0xA0
WS_Y_WORK = 0xA8
WS_W_NORM = 0xB0
WS_W_POS = 0xB8
WS_D_IND = 0xC0
WS_LN_Y = 0xC8
WS_ETA1 = 0xD0
WS_ETA2 = 0xD8
WS_MU2 = 0xE0
WS_V_BUF = 0xE8
WS_R_BUF = 0xF0
WS_VX_TMP = 0xF8
WS_X_WORK = 0x100
WS_Y_ACT = 0x108
WS_D_ACT = 0x110
WS_LNY_ACT = 0x118
WS_W_ACT = 0x120
WS_WPOS_ACT = 0x128
WS_X_ACT = 0x130
WS_LINK_X = 0x138
WS_PSU_MULT = 0x140
WS_BOOT_STORE = 0x148
WS_OUT_BUF = 0x150
WS_SCRATCH = 0x158
WS_CNTFRQ = 0x160
WS_T0 = 0x168
WS_TICKS = 0x170
WS_ITERS = 0x178
# 22 scalar diagnostics (f64) at 0x180..0x228
WS_SCALARS = 0x180
WS_W_TOT = 0x230
WS_W_POS_TOT = 0x238
WS_CAT_GROUP = 0x240  # 32 bytes (0x240..0x25F)
WS_HDR_BYTES = 0x280

# Scratch sub-offsets (relative to WS_SCRATCH)
SC_BETA1 = 17152
SC_BETA2 = 17408
SC_AME = 17664
SC_RB1 = 17920
SC_RB2 = 18176
SC_RAME = 18432
SC_LINK_BETA = 18688
SC_LINK_L = 18720
SC_E2_RHS = 18800
SC_E2_SOL = 18832
SC_RLINK_BETA = 18864
SC_ARGS = 18944
SC_TOTAL = 20480


def _emit_alloc_ws_slice(asm: Arm64Asm, ws_off: int, size_reg: int) -> None:
    """Assign current bump pointer x20 to [x19, #ws_off], advance x20 by size_reg (16B aligned)."""
    asm.str(20, 19, ws_off)
    asm.add(20, 20, size_reg)
    asm.add_imm(20, 20, 15)
    asm.movn(9, 15)  # ~15
    asm.and_reg(20, 20, 9)


def _emit_check_f64_finite_reg(asm: Arm64Asm, bits_reg: int, fail_lbl: str, mask_reg: int = 15) -> None:
    """Branch to fail_lbl if 64-bit IEEE-754 double bits are NaN or +/-Inf."""
    asm.and_reg(14, bits_reg, mask_reg)
    asm.cmp(14, mask_reg)
    asm.b_cond("eq", fail_lbl)


def build_twopm_binary(out_path: pathlib.Path | None = None) -> dict:
    if out_path is None:
        out_path = ROOT / "dist" / "twopm_arm64"

    asm = Arm64Asm()
    exp_labels = add_neon_exp_constants(asm, "_exp")

    c_zero = asm.add_f64_const("_m_zero", 0.0)
    c_one = asm.add_f64_const("_m_one", 1.0)
    c_three = asm.add_f64_const("_m_three", 3.0)
    c_zero2 = asm.add_f64x2_const("_m_zero2", 0.0)
    c_one2 = asm.add_f64x2_const("_m_one2", 1.0)
    asm.add_rodata("_flag_test_math", b"--test-math\x00", align=4)

    # =========================================================================
    # ENTRY POINT (macOS dyld LC_MAIN: x0 = argc, x1 = argv)
    # =========================================================================
    asm.label("_main")
    asm.mov(26, 0)  # argc
    asm.mov(27, 1)  # argv

    # Dispatch: argc == 4 -> check "--test-math"; argc == 3 -> standard run; else exit(1)
    asm.cmp_imm(26, 4)
    asm.b_cond("eq", "_check_test_math")
    asm.cmp_imm(26, 3)
    asm.b_cond("eq", "_mode_twopm")
    emit_exit(asm, 1)

    asm.label("_check_test_math")
    asm.ldr(0, 27, 8)  # argv[1]
    asm.adr(1, "_flag_test_math")
    asm.bl("_streq")
    asm.cbnz(0, "_mode_test_math")
    emit_exit(asm, 1)

    # =========================================================================
    # MODE 1: --test-math <in.bin> <out.bin>
    # Direct end-to-end verification of our raw NEON .2d exp_2d & ln_2d!
    # =========================================================================
    asm.label("_mode_test_math")
    asm.ldr(0, 27, 16)  # argv[2] = in_path
    asm.movz(1, 16)  # min_size = 16
    asm.bl("_open_read_private")
    asm.mov(19, 0)  # in_ptr
    asm.mov(20, 1)  # in_size
    asm.mov(21, 2)  # in_dev
    asm.mov(22, 3)  # in_ino

    # Validate header: magic == TWPMMTH1, 2 <= M <= 1_000_000, M even, in_size == 16 + 16*M
    asm.ldr(9, 19, 0)
    asm.mov_imm64(10, MAGIC_MATH_IN)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err3")
    asm.ldr(23, 19, 8)  # M
    asm.cmp_imm(23, 2)
    asm.b_cond("lo", "_err3")
    asm.mov_imm64(10, 1_000_000)
    asm.cmp(23, 10)
    asm.b_cond("hi", "_err3")
    asm.tbnz(23, 0, "_err3")
    asm.lsl_imm(9, 23, 4)
    asm.add_imm(9, 9, 16)
    asm.cmp(20, 9)
    asm.b_cond("ne", "_err3")

    # Validate finiteness of exp_in[M] and finiteness + >0 of ln_in[M]
    asm.mov_imm64(15, 0x7FF0000000000000)
    asm.add_imm(9, 19, 16)  # exp_in
    asm.lsl_imm(10, 23, 3)
    asm.add(10, 9, 10)  # ln_in
    asm.mov(11, 23)
    asm.ldr_d_lit(1, c_zero)
    tm_val = "_tm_val"
    asm.label(tm_val)
    asm.ldr_post(12, 9, 8)
    _emit_check_f64_finite_reg(asm, 12, "_err7", 15)
    asm.ldr_post(13, 10, 8)
    _emit_check_f64_finite_reg(asm, 13, "_err7", 15)
    asm.fmov_d_x(0, 13)
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_tm_val_pos")
    asm.b("_err7")
    asm.label("_tm_val_pos")
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", tm_val)

    # Allocate output buffer via mmap_anon (rounded to 16 KiB)
    asm.mov_imm64(10, 16383)
    asm.add(24, 20, 10)
    asm.movn(10, 16383)
    asm.and_reg(24, 24, 10)
    emit_mmap_anon(asm, 24, 25, err_code=6)

    # Write output header
    asm.mov_imm64(9, MAGIC_MATH_OT)
    asm.str(9, 25, 0)
    asm.str(23, 25, 8)

    # Run _exp_2d and _ln_2d on all M pairs
    asm.add_imm(9, 19, 16)  # exp_in
    asm.lsl_imm(10, 23, 3)
    asm.add(10, 9, 10)  # ln_in
    asm.add_imm(11, 25, 16)  # exp_out
    asm.lsl_imm(12, 23, 3)
    asm.add(12, 11, 12)  # ln_out
    asm.lsr_imm(13, 23, 1)  # M / 2 pairs
    tm_run = "_tm_run"
    asm.label(tm_run)
    asm.ldr_q_post(0, 9, 16)
    asm.bl("_exp_2d")
    asm.str_q_post(0, 11, 16)
    asm.ldr_q_post(0, 10, 16)
    asm.bl("_ln_2d")
    asm.str_q_post(0, 12, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", tm_run)

    # Post-compute finiteness check on all 2*M math outputs (exit 8 on any NaN/Inf)
    asm.mov_imm64(15, 0x7FF0000000000000)
    asm.add_imm(9, 25, 16)
    asm.lsl_imm(10, 23, 1)  # 2 * M
    tm_chk = "_tm_chk"
    asm.label(tm_chk)
    asm.ldr_post(12, 9, 8)
    _emit_check_f64_finite_reg(asm, 12, "_err8", 15)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", tm_chk)

    # Write output via TOCTOU-free _write_file_no_alias
    asm.ldr(0, 27, 24)  # argv[3] = out_path
    asm.mov(1, 25)
    asm.mov(2, 20)
    asm.mov(3, 21)
    asm.mov(4, 22)
    asm.bl("_write_file_no_alias")
    emit_exit(asm, 0)

    # =========================================================================
    # MODE 2: Full Two-Part Model + Diagnostics + Rao-Wu PSU Bootstrap
    # =========================================================================
    asm.label("_mode_twopm")
    asm.ldr(0, 27, 8)  # argv[1] = in_path
    asm.movz(1, 96)  # TWPMIN02 header is 96 bytes
    asm.bl("_open_read_private")
    # Save temporarily in x20..x23 until workspace is allocated
    asm.mov(20, 0)  # in_ptr
    asm.mov(21, 1)  # in_size
    asm.mov(22, 2)  # in_dev
    asm.mov(23, 3)  # in_ino

    # --- Header & Bounds Validation (exit 3) ---
    asm.ldr(9, 20, 0)
    asm.mov_imm64(10, MAGIC_IN)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err3")

    asm.ldr(24, 20, 8)  # N
    asm.ldr(25, 20, 16)  # P
    asm.ldr(26, 20, 24)  # H
    asm.ldr(28, 20, 32)  # G (note: x27 still holds argv!)

    asm.cmp_imm(24, 4)
    asm.b_cond("lo", "_err3")
    asm.mov_imm64(10, 500_000)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_err3")

    asm.cmp_imm(25, 2)
    asm.b_cond("lo", "_err3")
    asm.cmp_imm(25, 32)
    asm.b_cond("hi", "_err3")

    asm.cbz(26, "_err3")
    asm.mov_imm64(10, 10_000)
    asm.cmp(26, 10)
    asm.b_cond("hi", "_err3")

    asm.cmp_imm(28, 2)
    asm.b_cond("lo", "_err3")
    asm.mov_imm64(10, 50_000)
    asm.cmp(28, 10)
    asm.b_cond("hi", "_err3")

    # B != 1 and B <= 5000
    asm.ldr(9, 20, 40)  # B
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_err3")
    asm.mov_imm64(10, 5_000)
    asm.cmp(9, 10)
    asm.b_cond("hi", "_err3")

    # bin_mask: bit 0 must be 0, bits >= P must be 0
    asm.ldr(9, 20, 56)  # bin_mask
    asm.tbnz(9, 0, "_err3")
    asm.movz(10, 1)
    asm.lslv(10, 10, 25)
    asm.sub_imm(10, 10, 1)  # (1 << P) - 1
    asm.and_reg(11, 9, 10)
    asm.cmp(11, 9)
    asm.b_cond("ne", "_err3")

    # Validate cat_group[0..31] at header offset 64..95 (exit 3)
    #   - k >= P => cat_group[k] == 0
    #   - cat_group[k] <= 31
    #   - cat_group[k] > 0 => ((bin_mask >> k) & 1) == 1
    asm.add_imm(10, 20, 64)  # cat_group base
    asm.movz(11, 0)  # k = 0..31
    v_cg = "_v_cg"
    v_cg_next = "_v_cg_next"
    asm.label(v_cg)
    asm.cmp_imm(11, 32)
    asm.b_cond("hs", "_v_cg_done")
    asm.ldrb_reg(12, 10, 11)  # g = cat_group[k]
    asm.cmp_imm(12, 31)
    asm.b_cond("hi", "_err3")
    asm.cbz(12, v_cg_next)
    asm.cmp(11, 25)
    asm.b_cond("hs", "_err3")
    asm.lsrv(13, 9, 11)
    asm.tbz(13, 0, "_err3")
    asm.label(v_cg_next)
    asm.add_imm(11, 11, 1)
    asm.b(v_cg)
    asm.label("_v_cg_done")

    # Overflow-safe expected input size check
    # meta_bytes = 96 + 8*H + 8*G; data_off = (meta_bytes + 15) & ~15
    asm.add(9, 26, 28)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 96)
    asm.add_imm(9, 9, 15)
    asm.movn(10, 15)
    asm.and_reg(11, 9, 10)  # x11 = data_off

    # f64_bytes = (P + 2) * N * 8 (check umulh == 0)
    asm.add_imm(9, 25, 2)
    asm.umulh(10, 9, 24)
    asm.cbnz(10, "_err3")
    asm.mul(9, 9, 24)
    asm.lsl_imm(10, 9, 3)
    asm.lsr_imm(12, 10, 3)
    asm.cmp(12, 9)
    asm.b_cond("ne", "_err3")
    asm.adds(12, 11, 10)
    asm.b_cond("cs", "_err3")
    asm.cmp(21, 12)
    asm.b_cond("ne", "_err3")

    # Validate strata partition [0, G) with s_count[h] >= 2
    asm.add_imm(9, 20, 96)  # s_start (after 96-byte header)
    asm.lsl_imm(10, 26, 2)
    asm.add(10, 9, 10)  # s_count
    asm.movz(12, 0)  # g_cursor
    asm.mov(13, 26)  # H
    v_str = "_v_str"
    asm.label(v_str)
    asm.ldr_w_post(14, 9, 4)
    asm.ldr_w_post(15, 10, 4)
    asm.cmp(14, 12)
    asm.b_cond("ne", "_err3")
    asm.cmp_imm(15, 2)
    asm.b_cond("lo", "_err3")
    asm.add(12, 12, 15)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", v_str)
    asm.cmp(12, 28)
    asm.b_cond("ne", "_err3")

    # Validate PSUs partition [0, N) with p_count[g] >= 1
    # Note: x10 now points right to p_start!
    asm.mov(9, 10)  # p_start
    asm.lsl_imm(10, 28, 2)
    asm.add(10, 9, 10)  # p_count
    asm.movz(12, 0)  # n_cursor
    asm.mov(13, 28)  # G
    v_psu = "_v_psu"
    asm.label(v_psu)
    asm.ldr_w_post(14, 9, 4)
    asm.ldr_w_post(15, 10, 4)
    asm.cmp(14, 12)
    asm.b_cond("ne", "_err3")
    asm.cbz(15, "_err3")
    asm.add(12, 12, 15)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", v_psu)
    asm.cmp(12, 24)
    asm.b_cond("ne", "_err3")

    # --- Strict Finiteness & Domain Validation on y, w, X (exit 7) ---
    asm.add(9, 20, 11)  # y_in
    asm.lsl_imm(10, 24, 3)
    asm.add(10, 9, 10)  # w_in
    asm.mov_imm64(15, 0x7FF0000000000000)
    asm.ldr_d_lit(1, c_zero)
    asm.movz(12, 0)  # n_pos = 0
    asm.mov(13, 24)  # N
    v_yw = "_v_yw"
    asm.label(v_yw)
    asm.ldr_post(6, 9, 8)  # bits(y)
    _emit_check_f64_finite_reg(asm, 6, "_err7", 15)
    asm.fmov_d_x(0, 6)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_v_y_ge0")
    asm.b("_err7")
    asm.label("_v_y_ge0")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_v_y_pos")
    asm.b("_v_y_npos")
    asm.label("_v_y_pos")
    asm.add_imm(12, 12, 1)
    asm.label("_v_y_npos")
    asm.ldr_post(7, 10, 8)  # bits(w)
    _emit_check_f64_finite_reg(asm, 7, "_err7", 15)
    asm.fmov_d_x(0, 7)
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_v_w_pos")
    asm.b("_err7")
    asm.label("_v_w_pos")
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", v_yw)

    # Require n_pos > P and n_pos < N (guards zero-positive-spending & all-positive separation!)
    asm.cmp(12, 25)
    asm.b_cond("ls", "_err7")
    asm.cmp(12, 24)
    asm.b_cond("hs", "_err7")
    asm.mov(17, 12)  # temporarily hold n_pos in x17

    # Validate X_in[0..P-1][0..N-1]: finite, and if binary bit set, must be 0.0 or 1.0
    # Note: x10 now points right at X_in!
    asm.ldr(16, 20, 56)  # bin_mask
    asm.ldr_d_lit(2, c_one)
    asm.movz(12, 0)  # p = 0
    v_xp = "_v_xp"
    v_xi = "_v_xi"
    v_xnext = "_v_xnext"
    asm.label(v_xp)
    asm.cmp(12, 25)
    asm.b_cond("hs", "_v_xdone")
    asm.mov(13, 24)  # N
    asm.label(v_xi)
    asm.ldr_post(6, 10, 8)
    _emit_check_f64_finite_reg(asm, 6, "_err7", 15)
    asm.tbz(16, 0, "_v_xi_ok")
    asm.fmov_d_x(0, 6)
    asm.fcmp_d(0, 1)  # == 0.0?
    asm.b_cond("eq", "_v_xi_ok")
    asm.fcmp_d(0, 2)  # == 1.0?
    asm.b_cond("eq", "_v_xi_ok")
    asm.b("_err7")
    asm.label("_v_xi_ok")
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", v_xi)
    asm.label(v_xnext)
    asm.lsr_imm(16, 16, 1)
    asm.add_imm(12, 12, 1)
    asm.b(v_xp)
    asm.label("_v_xdone")

    # Validate mutual exclusivity of categorical dummy groups (exit 7 if sum > 1 in any row!)
    # For each row i in 0..N-1: maintain a 32-bit mask of groups already active (== 1.0) in row i
    asm.add(9, 20, 11)
    asm.lsl_imm(10, 24, 4)  # 2 * N * 8
    asm.add(9, 9, 10)  # x9 = X_in base
    asm.lsl_imm(10, 24, 3)  # x10 = col_bytes_in = N * 8
    asm.add_imm(14, 20, 64)  # x14 = cat_group[32]
    asm.movz(12, 0)  # i = 0
    v_mx_i = "_v_mx_i"
    v_mx_p = "_v_mx_p"
    v_mx_pnext = "_v_mx_pnext"
    asm.label(v_mx_i)
    asm.cmp(12, 24)
    asm.b_cond("hs", "_v_mx_done")
    asm.movz(15, 0)  # seen_groups_mask = 0
    asm.movz(13, 1)  # p = 1..P-1
    asm.label(v_mx_p)
    asm.cmp(13, 25)
    asm.b_cond("hs", "_v_mx_inext")
    asm.ldrb_reg(6, 14, 13)  # g = cat_group[p]
    asm.cbz(6, v_mx_pnext)
    asm.mul(7, 13, 10)
    asm.add(7, 9, 7)
    asm.ldr_d_reg_lsl3(0, 7, 12)  # X_in[p][i]
    asm.fcmp_d(0, 1)  # == 0.0? (d1 still holds 0.0)
    asm.b_cond("eq", v_mx_pnext)
    asm.movz(7, 1)
    asm.lslv(7, 7, 6)  # 1 << g
    asm.and_reg(8, 15, 7)
    asm.cbnz(8, "_err7")  # two mutually exclusive dummies == 1.0 in same row!
    asm.orr_reg(15, 15, 7)
    asm.label(v_mx_pnext)
    asm.add_imm(13, 13, 1)
    asm.b(v_mx_p)
    asm.label("_v_mx_inext")
    asm.add_imm(12, 12, 1)
    asm.b(v_mx_i)
    asm.label("_v_mx_done")

    # --- Allocate Single Contiguous Anonymous Workspace via SYS_mmap (outside timer) ---
    # N_pad = (N + 1) & ~1
    asm.add_imm(9, 24, 1)
    asm.movn(10, 1)
    asm.and_reg(12, 9, 10)  # x12 = N_pad

    # Total workspace bytes:
    #   WS_HDR_BYTES + (19 + 2*P)*N_pad*8 + G*8 + (3*P + 2)*B*8 + (240 + 12*P*8) + SC_TOTAL + 65536
    asm.lsl_imm(9, 25, 1)
    asm.add_imm(9, 9, 19)  # 19 + 2*P
    asm.mul(9, 9, 12)
    asm.lsl_imm(9, 9, 3)  # (19 + 2*P)*N_pad*8
    asm.lsl_imm(10, 28, 3)  # G * 8
    asm.add(9, 9, 10)
    asm.ldr(10, 20, 40)  # B
    asm.add(13, 25, 25)
    asm.add(13, 13, 25)
    asm.add_imm(13, 13, 2)  # 3*P + 2
    asm.mul(10, 10, 13)
    asm.lsl_imm(10, 10, 3)  # (3*P + 2) * B * 8
    asm.add(9, 9, 10)
    asm.mov_imm64(10, WS_HDR_BYTES + SC_TOTAL + 65536)
    asm.add(9, 9, 10)
    # Round up to 16 KiB page
    asm.mov_imm64(10, 16383)
    asm.add(9, 9, 10)
    asm.movn(10, 16383)
    asm.and_reg(9, 9, 10)
    # Save x11 (data_off), x12 (N_pad), x17 (n_pos) on stack across mmap syscall
    asm.stp_pre(11, 12, SP, -16)
    asm.stp_pre(17, 27, SP, -16)
    emit_mmap_anon(asm, 9, 19, err_code=6)  # x19 = permanent workspace pointer!
    asm.ldp_post(17, 27, SP, 16)
    asm.ldp_post(11, 12, SP, 16)

    # Populate Workspace Control Struct at [x19 + ...]
    asm.str(20, 19, WS_IN_PTR)
    asm.str(21, 19, WS_IN_SIZE)
    asm.str(22, 19, WS_IN_DEV)
    asm.str(23, 19, WS_IN_INO)
    asm.ldr(9, 27, 16)  # argv[2] = out_path
    asm.str(9, 19, WS_OUT_PATH)
    asm.str(24, 19, WS_N)
    asm.str(25, 19, WS_P)
    asm.str(26, 19, WS_H)
    asm.str(28, 19, WS_G)
    asm.ldr(9, 20, 40)
    asm.str(9, 19, WS_B)
    asm.ldr(9, 20, 48)
    asm.str(9, 19, WS_SEED)
    asm.ldr(9, 20, 56)
    asm.str(9, 19, WS_BIN_MASK)
    asm.str(12, 19, WS_N_PAD)
    asm.str(17, 19, WS_N_POS)

    # Copy 32-byte cat_group[0..31] into WS_CAT_GROUP
    for q_off in (0, 8, 16, 24):
        asm.ldr(9, 20, 64 + q_off)
        asm.str(9, 19, WS_CAT_GROUP + q_off)

    # Input sub-pointers (after 96-byte header)
    asm.add_imm(9, 20, 96)
    asm.str(9, 19, WS_S_START)
    asm.lsl_imm(10, 26, 2)
    asm.add(9, 9, 10)
    asm.str(9, 19, WS_S_COUNT)
    asm.add(9, 9, 10)
    asm.str(9, 19, WS_P_START)
    asm.lsl_imm(10, 28, 2)
    asm.add(9, 9, 10)
    asm.str(9, 19, WS_P_COUNT)

    asm.add(9, 20, 11)  # y_in
    asm.str(9, 19, WS_Y_IN)
    asm.lsl_imm(10, 24, 3)
    asm.add(9, 9, 10)  # w_in
    asm.str(9, 19, WS_W_IN)
    asm.add(9, 9, 10)  # X_in
    asm.str(9, 19, WS_X_IN)

    # Bump-allocate all aligned buffers inside workspace using x20
    asm.add_imm(20, 19, WS_HDR_BYTES)
    asm.lsl_imm(21, 12, 3)  # vec_bytes = N_pad * 8
    for off in (
        WS_Y_WORK,
        WS_W_NORM,
        WS_W_POS,
        WS_D_IND,
        WS_LN_Y,
        WS_ETA1,
        WS_ETA2,
        WS_MU2,
        WS_V_BUF,
        WS_R_BUF,
        WS_VX_TMP,
        WS_Y_ACT,
        WS_D_ACT,
        WS_LNY_ACT,
        WS_W_ACT,
        WS_WPOS_ACT,
    ):
        _emit_alloc_ws_slice(asm, off, 21)

    asm.mul(22, 25, 21)  # P * N_pad * 8
    _emit_alloc_ws_slice(asm, WS_X_WORK, 22)
    _emit_alloc_ws_slice(asm, WS_X_ACT, 22)

    asm.add(22, 21, 21)
    asm.add(22, 22, 21)  # 3 * N_pad * 8
    _emit_alloc_ws_slice(asm, WS_LINK_X, 22)

    asm.lsl_imm(22, 28, 3)  # G * 8
    _emit_alloc_ws_slice(asm, WS_PSU_MULT, 22)

    asm.ldr(22, 19, WS_B)
    asm.add(9, 25, 25)
    asm.add(9, 9, 25)
    asm.add_imm(9, 9, 2)  # 3*P + 2
    asm.mul(22, 22, 9)
    asm.lsl_imm(22, 22, 3)  # (3*P + 2) * B * 8
    _emit_alloc_ws_slice(asm, WS_BOOT_STORE, 22)

    asm.movz(9, 96)
    asm.mul(22, 25, 9)
    asm.add_imm(22, 22, 240)  # 64 + 176 + 12*P*8
    _emit_alloc_ws_slice(asm, WS_OUT_BUF, 22)

    asm.mov_imm64(22, SC_TOTAL)
    _emit_alloc_ws_slice(asm, WS_SCRATCH, 22)

    # Copy y_in -> y_work and X_in -> X_work (padded stride N_pad, outside compute timer!)
    asm.ldr(9, 19, WS_Y_IN)
    asm.ldr(10, 19, WS_Y_WORK)
    asm.mov(11, 24)
    cp_y = "_cp_y"
    asm.label(cp_y)
    asm.ldr_post(13, 9, 8)
    asm.str_post(13, 10, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", cp_y)

    asm.ldr(9, 19, WS_X_IN)
    asm.ldr(10, 19, WS_X_WORK)
    asm.movz(14, 0)  # p = 0
    cp_xp = "_cp_xp"
    cp_xi = "_cp_xi"
    asm.label(cp_xp)
    asm.cmp(14, 25)
    asm.b_cond("hs", "_cp_xdone")
    asm.mul(15, 14, 21)  # p * N_pad * 8
    asm.add(15, 10, 15)
    asm.mov(11, 24)
    asm.label(cp_xi)
    asm.ldr_post(13, 9, 8)
    asm.str_post(13, 15, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", cp_xi)
    asm.add_imm(14, 14, 1)
    asm.b(cp_xp)
    asm.label("_cp_xdone")

    # =========================================================================
    # COMPUTE-ONLY TIMER START (CNTVCT_EL0 + live CNTFRQ_EL0)
    # =========================================================================
    asm.mrs_cntfrq(9)
    asm.str(9, 19, WS_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 19, WS_T0)

    # --- Stage 1: Normalize weights, build d_ind, w_pos, ln_y (NEON _ln_2d), obs summaries ---
    asm.ldr(9, 19, WS_W_IN)
    asm.ldr(10, 19, WS_N)
    asm.ldr_d_lit(0, c_zero)  # w_sum_raw
    st1_wsum = "_st1_wsum"
    asm.label(st1_wsum)
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(0, 0, 1)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", st1_wsum)

    asm.ldr(10, 19, WS_N)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(2, 0, 1)  # d2 = w_mean
    asm.str_d(2, 19, WS_SCALARS + 15 * 8)
    asm.ldr_d_lit(3, c_one)
    asm.fdiv_d(3, 3, 2)  # d3 = inv_w_mean

    asm.ldr(9, 19, WS_W_IN)
    asm.ldr(10, 19, WS_Y_WORK)
    asm.ldr(11, 19, WS_W_NORM)
    asm.ldr(12, 19, WS_W_POS)
    asm.ldr(13, 19, WS_D_IND)
    asm.ldr(14, 19, WS_N)
    asm.ldr_d_lit(4, c_zero)  # w_tot
    asm.ldr_d_lit(5, c_zero)  # w_pos_tot
    asm.ldr_d_lit(6, c_zero)  # sum_wy
    asm.ldr_d_lit(7, c_zero)  # 0.0
    asm.ldr_d_lit(8, c_one)  # 1.0
    st1_loop = "_st1_loop"
    asm.label(st1_loop)
    asm.ldr_d_post(0, 9, 8)  # w_in
    asm.fmul_d(0, 0, 3)  # wn
    asm.str_d_post(0, 11, 8)
    asm.fadd_d(4, 4, 0)
    asm.ldr_d_post(1, 10, 8)  # y
    asm.fmadd_d(6, 0, 1, 6)  # sum_wy += wn * y
    asm.fcmp_d(1, 7)
    asm.b_cond("gt", "_st1_pos")
    asm.str_d_post(7, 13, 8)  # d_ind = 0
    asm.str_d_post(7, 12, 8)  # w_pos = 0
    asm.b("_st1_next")
    asm.label("_st1_pos")
    asm.str_d_post(8, 13, 8)  # d_ind = 1
    asm.str_d_post(0, 12, 8)  # w_pos = wn
    asm.fadd_d(5, 5, 0)  # w_pos_tot += wn
    asm.label("_st1_next")
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", st1_loop)

    asm.str_d(4, 19, WS_W_TOT)
    asm.str_d(5, 19, WS_W_POS_TOT)
    asm.fdiv_d(0, 6, 4)  # obs_mean_y
    asm.str_d(0, 19, WS_SCALARS + 11 * 8)
    asm.fdiv_d(0, 5, 4)  # obs_pos_rate
    asm.str_d(0, 19, WS_SCALARS + 13 * 8)
    asm.fdiv_d(0, 6, 5)  # obs_pos_mean_y
    asm.str_d(0, 19, WS_SCALARS + 14 * 8)

    # Vectorized NEON _ln_2d for ln_y[0..N_pad-1] (safe y_safe = bsl(y>0, y, 1.0))
    asm.ldr(9, 19, WS_Y_WORK)
    asm.ldr(10, 19, WS_LN_Y)
    asm.ldr(11, 19, WS_N_PAD)
    asm.lsr_imm(11, 11, 1)
    asm.ldr_q_lit(10, c_zero2)
    asm.ldr_q_lit(11, c_one2)
    st1_ln = "_st1_ln"
    asm.label(st1_ln)
    asm.ldr_q_post(7, 9, 16)
    asm.fcmgt_2d(8, 7, 10)  # pos = (y > 0)
    asm.orr_v16b(0, 8, 8)
    asm.bsl_16b(0, 7, 11)  # pos ? y : 1.0
    asm.bl("_ln_2d")
    asm.bsl_16b(8, 0, 10)  # pos ? ln(y) : 0.0
    asm.str_q_post(8, 10, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", st1_ln)

    # --- Stage 2: Part 1 — Survey-Weighted Logit IRLS ---
    # Zero beta1[0..P-1] at scratch + SC_BETA1
    asm.ldr(20, 19, WS_SCRATCH)
    asm.mov_imm64(9, SC_BETA1)
    asm.add(9, 20, 9)
    asm.ldr(10, 19, WS_P)
    asm.ldr_d_lit(0, c_zero)
    z_b1 = "_z_b1"
    asm.label(z_b1)
    asm.str_d_post(0, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", z_b1)

    asm.mov_imm64(21, SC_ARGS)
    asm.add(21, 20, 21)  # args struct ptr
    asm.ldr(9, 19, WS_X_WORK)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_D_IND)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_W_NORM)
    asm.str(9, 21, 16)
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 24)
    asm.str(9, 21, 32)
    asm.ldr(9, 19, WS_P)
    asm.str(9, 21, 40)
    asm.mov_imm64(9, SC_BETA1)
    asm.add(9, 20, 9)
    asm.str(9, 21, 48)
    asm.ldr(9, 19, WS_ETA1)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_V_BUF)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_VX_TMP)
    asm.str(9, 21, 80)
    asm.str(20, 21, 88)

    asm.mov(0, 21)
    asm.bl("_fit_logit_irls")
    asm.cbz(0, "_err8")
    asm.str_d(0, 19, WS_SCALARS + 0 * 8)  # ll1
    asm.str(1, 19, WS_ITERS)  # it1 in bits 0..15

    # --- Stage 3: Part 2 — Survey-Weighted Gamma-Log IRLS ---
    asm.ldr(20, 19, WS_SCRATCH)
    asm.mov_imm64(9, SC_BETA2)
    asm.add(9, 20, 9)
    asm.ldr(10, 19, WS_P)
    asm.ldr_d_lit(0, c_zero)
    z_b2 = "_z_b2"
    asm.label(z_b2)
    asm.str_d_post(0, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", z_b2)
    # beta2[0] = ln(obs_pos_mean_y) via _ln_2d
    asm.ldr_d(0, 19, WS_SCALARS + 14 * 8)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_ln_2d")
    asm.mov_imm64(9, SC_BETA2)
    asm.add(9, 20, 9)
    asm.str_d(0, 9, 0)

    asm.mov_imm64(21, SC_ARGS)
    asm.add(21, 20, 21)
    asm.ldr(9, 19, WS_X_WORK)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_Y_WORK)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_LN_Y)
    asm.str(9, 21, 16)
    asm.ldr(9, 19, WS_W_POS)
    asm.str(9, 21, 24)
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 32)
    asm.str(9, 21, 40)
    asm.ldr(9, 19, WS_P)
    asm.str(9, 21, 48)
    asm.mov_imm64(9, SC_BETA2)
    asm.add(9, 20, 9)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_ETA2)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_VX_TMP)
    asm.str(9, 21, 80)
    asm.str(20, 21, 88)
    asm.movz(9, 0)
    asm.str(9, 21, 96)  # L_out = NULL

    asm.mov(0, 21)
    asm.bl("_fit_gamma_log_irls")
    asm.cbz(0, "_err8")
    asm.str_d(0, 19, WS_SCALARS + 1 * 8)  # dev2
    asm.ldr(9, 19, WS_ITERS)
    asm.lsl_imm(1, 1, 16)
    asm.orr_reg(9, 9, 1)
    asm.str(9, 19, WS_ITERS)

    # Compute mu2 = exp(eta2) and Pearson dispersion phi_hat (NEON .2d)
    emit_exp_2d_preload_regs(asm, exp_labels)
    asm.movi_v16b(15, 0)  # chi2 acc
    asm.ldr(9, 19, WS_ETA2)
    asm.ldr(10, 19, WS_MU2)
    asm.ldr(11, 19, WS_Y_WORK)
    asm.ldr(12, 19, WS_W_POS)
    asm.ldr(13, 19, WS_N_PAD)
    asm.lsr_imm(13, 13, 1)
    phi_loop = "_phi_loop"
    asm.label(phi_loop)
    asm.ldr_q_post(0, 9, 16)
    emit_exp_2d_inline_hoisted(asm)  # v0 = mu2
    asm.str_q_post(0, 10, 16)
    asm.ldr_q_post(6, 11, 16)  # y
    asm.ldr_q_post(7, 12, 16)  # w_pos
    asm.fsub_2d(1, 6, 0)
    asm.fdiv_2d(1, 1, 0)  # (y - mu) / mu
    asm.fmul_2d(1, 1, 1)
    asm.fmla_2d(15, 7, 1)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", phi_loop)

    asm.faddp_d(0, 15)
    asm.ldr_d(1, 19, WS_W_POS_TOT)
    asm.ldr(9, 19, WS_P)
    asm.ucvtf_d_x(2, 9)
    asm.fsub_d(1, 1, 2)  # d1 = w_pos_tot - P
    asm.ldr_d_lit(3, c_zero)
    asm.fcmp_d(1, 3)
    asm.b_cond("gt", "_phi_den_ok")
    asm.b("_err8")
    asm.label("_phi_den_ok")
    asm.fdiv_d(0, 0, 1)
    asm.fcmp_d(0, 3)
    asm.b_cond("gt", "_phi_val_ok")
    asm.b("_err8")
    asm.label("_phi_val_ok")
    asm.str_d(0, 19, WS_SCALARS + 2 * 8)  # phi_hat

    # --- Stage 4: Vectorized NEON Manning-Mullahy (2001) Modified Park Test ---
    asm.ldr(0, 19, WS_W_POS)
    asm.ldr(1, 19, WS_Y_WORK)
    asm.ldr(2, 19, WS_MU2)
    asm.ldr(3, 19, WS_ETA2)
    asm.ldr(4, 19, WS_V_BUF)
    asm.ldr(5, 19, WS_N_PAD)
    asm.movz(6, 1)  # need_se = 1
    asm.bl("_compute_park")
    asm.cbz(0, "_err8")
    asm.str_d(0, 19, WS_SCALARS + 3 * 8)  # park_alpha
    asm.str_d(1, 19, WS_SCALARS + 4 * 8)  # park_lambda
    asm.str_d(2, 19, WS_SCALARS + 5 * 8)  # park_se

    # --- Stage 5: Pregibon (1980) Link Test: Gamma-Log GLM of y on [1, eta2, eta2^2] ---
    asm.ldr(9, 19, WS_ETA2)
    asm.ldr(10, 19, WS_LINK_X)
    asm.ldr(11, 19, WS_N_PAD)
    asm.lsl_imm(12, 11, 3)  # stride_bytes
    asm.add(13, 10, 12)  # col 1
    asm.add(14, 13, 12)  # col 2
    asm.lsr_imm(11, 11, 1)
    asm.ldr_q_lit(1, c_one2)
    lx_loop = "_lx_loop"
    asm.label(lx_loop)
    asm.ldr_q_post(0, 9, 16)
    asm.str_q_post(1, 10, 16)
    asm.str_q_post(0, 13, 16)
    asm.fmul_2d(2, 0, 0)
    asm.str_q_post(2, 14, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", lx_loop)

    asm.ldr(20, 19, WS_SCRATCH)
    asm.mov_imm64(9, SC_LINK_BETA)
    asm.add(9, 20, 9)
    asm.ldr_d_lit(0, c_zero)
    asm.ldr_d_lit(1, c_one)
    asm.str_d(0, 9, 0)
    asm.str_d(1, 9, 8)
    asm.str_d(0, 9, 16)

    asm.mov_imm64(21, SC_ARGS)
    asm.add(21, 20, 21)
    asm.ldr(10, 19, WS_LINK_X)
    asm.str(10, 21, 0)
    asm.ldr(10, 19, WS_Y_WORK)
    asm.str(10, 21, 8)
    asm.ldr(10, 19, WS_LN_Y)
    asm.str(10, 21, 16)
    asm.ldr(10, 19, WS_W_POS)
    asm.str(10, 21, 24)
    asm.ldr(10, 19, WS_N_PAD)
    asm.str(10, 21, 32)
    asm.str(10, 21, 40)
    asm.movz(10, 3)
    asm.str(10, 21, 48)
    asm.str(9, 21, 56)  # link_beta
    asm.ldr(10, 19, WS_V_BUF)  # link eta_buf
    asm.str(10, 21, 64)
    asm.ldr(10, 19, WS_R_BUF)
    asm.str(10, 21, 72)
    asm.ldr(10, 19, WS_VX_TMP)
    asm.str(10, 21, 80)
    asm.str(20, 21, 88)
    asm.mov_imm64(10, SC_LINK_L)
    asm.add(10, 20, 10)
    asm.str(10, 21, 96)  # L_out = link_L

    asm.mov(0, 21)
    asm.bl("_fit_gamma_log_irls")
    asm.cbz(0, "_err8")
    asm.ldr(9, 19, WS_ITERS)
    asm.lsl_imm(1, 1, 32)
    asm.orr_reg(9, 9, 1)
    asm.str(9, 19, WS_ITERS)

    # Store link_b0, link_b1, link_b2
    asm.ldr(20, 19, WS_SCRATCH)
    asm.mov_imm64(9, SC_LINK_BETA)
    asm.add(9, 20, 9)
    asm.ldr_d(0, 9, 0)
    asm.str_d(0, 19, WS_SCALARS + 6 * 8)
    asm.ldr_d(0, 9, 8)
    asm.str_d(0, 19, WS_SCALARS + 7 * 8)
    asm.ldr_d(22, 9, 16)  # link_b2
    asm.str_d(22, 19, WS_SCALARS + 8 * 8)

    # Link Pearson dispersion & SE(link_b2)
    emit_exp_2d_preload_regs(asm, exp_labels)
    asm.movi_v16b(15, 0)
    asm.ldr(9, 19, WS_V_BUF)  # link eta
    asm.ldr(10, 19, WS_Y_WORK)
    asm.ldr(11, 19, WS_W_POS)
    asm.ldr(12, 19, WS_N_PAD)
    asm.lsr_imm(12, 12, 1)
    lphi_loop = "_lphi_loop"
    asm.label(lphi_loop)
    asm.ldr_q_post(0, 9, 16)
    emit_exp_2d_inline_hoisted(asm)  # mu_l
    asm.ldr_q_post(6, 10, 16)
    asm.ldr_q_post(7, 11, 16)
    asm.fsub_2d(1, 6, 0)
    asm.fdiv_2d(1, 1, 0)
    asm.fmul_2d(1, 1, 1)
    asm.fmla_2d(15, 7, 1)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", lphi_loop)

    asm.faddp_d(23, 15)  # link_chi2
    asm.ldr_d(1, 19, WS_W_POS_TOT)
    asm.ldr_d_lit(2, c_three)
    asm.fsub_d(1, 1, 2)  # w_pos_tot - 3
    asm.ldr_d_lit(3, c_zero)
    asm.fcmp_d(1, 3)
    asm.b_cond("gt", "_lphi_den_ok")
    asm.b("_err8")
    asm.label("_lphi_den_ok")
    asm.fdiv_d(23, 23, 1)  # d23 = link_phi
    asm.fcmp_d(23, 3)
    asm.b_cond("gt", "_lphi_val_ok")
    asm.b("_err8")
    asm.label("_lphi_val_ok")

    # Solve link_L * e2_sol = [0, 0, 1]
    asm.ldr(20, 19, WS_SCRATCH)
    asm.mov_imm64(9, SC_E2_RHS)
    asm.add(9, 20, 9)
    asm.ldr_d_lit(0, c_zero)
    asm.ldr_d_lit(1, c_one)
    asm.str_d(0, 9, 0)
    asm.str_d(0, 9, 8)
    asm.str_d(1, 9, 16)

    asm.mov_imm64(0, SC_LINK_L)
    asm.add(0, 20, 0)
    asm.mov(1, 9)
    asm.mov_imm64(2, SC_E2_SOL)
    asm.add(2, 20, 2)
    asm.movz(3, 3)
    asm.bl("_cholesky_solve")

    asm.mov_imm64(9, SC_E2_SOL)
    asm.add(9, 20, 9)
    asm.ldr_d(0, 9, 16)  # inv_H[2,2]
    asm.fmul_d(0, 0, 23)
    asm.ldr_d_lit(3, c_zero)
    asm.fcmp_d(0, 3)
    asm.b_cond("gt", "_lvar_ok")
    asm.b("_err8")
    asm.label("_lvar_ok")
    asm.fsqrt_d(0, 0)  # link_b2_se
    asm.str_d(0, 19, WS_SCALARS + 9 * 8)
    asm.ldr_d(1, 19, WS_SCALARS + 8 * 8)  # link_b2
    asm.fdiv_d(1, 1, 0)  # link_b2_z
    asm.str_d(1, 19, WS_SCALARS + 10 * 8)

    # --- Stage 6: Full-Sample Combined Unconditional AMEs ---
    asm.ldr(20, 19, WS_SCRATCH)
    asm.ldr(0, 19, WS_X_WORK)
    asm.ldr(1, 19, WS_N_PAD)
    asm.mov(2, 1)
    asm.ldr(3, 19, WS_P)
    asm.mov_imm64(4, SC_BETA1)
    asm.add(4, 20, 4)
    asm.ldr(5, 19, WS_ETA1)
    asm.bl("_compute_eta")

    asm.ldr(0, 19, WS_X_WORK)
    asm.ldr(1, 19, WS_N_PAD)
    asm.mov(2, 1)
    asm.ldr(3, 19, WS_P)
    asm.mov_imm64(4, SC_BETA2)
    asm.add(4, 20, 4)
    asm.ldr(5, 19, WS_ETA2)
    asm.bl("_compute_eta")

    asm.mov_imm64(21, SC_ARGS)
    asm.add(21, 20, 21)
    asm.ldr(9, 19, WS_X_WORK)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_W_NORM)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 16)
    asm.str(9, 21, 24)
    asm.ldr(9, 19, WS_P)
    asm.str(9, 21, 32)
    asm.ldr(9, 19, WS_BIN_MASK)
    asm.str(9, 21, 40)
    asm.mov_imm64(9, SC_BETA1)
    asm.add(9, 20, 9)
    asm.str(9, 21, 48)
    asm.mov_imm64(9, SC_BETA2)
    asm.add(9, 20, 9)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_ETA1)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_ETA2)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_V_BUF)
    asm.str(9, 21, 80)
    asm.ldr(9, 19, WS_MU2)
    asm.str(9, 21, 88)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 96)
    asm.mov_imm64(9, SC_AME)
    asm.add(9, 20, 9)
    asm.str(9, 21, 104)
    asm.add_imm(9, 19, WS_CAT_GROUP)
    asm.str(9, 21, 112)
    asm.ldr(9, 19, WS_LINK_X)
    asm.str(9, 21, 120)

    asm.mov(0, 21)
    asm.bl("_compute_ames")
    asm.mov_imm64(9, SC_AME)
    asm.add(9, 20, 9)
    asm.ldr_d(0, 9, 0)
    asm.str_d(0, 19, WS_SCALARS + 12 * 8)  # pred_mean_y = ame[0]

    # Zero-initialize diagnostic bootstrap slots [16..21]
    asm.ldr_d_lit(0, c_zero)
    for sc_i in range(16, 22):
        asm.str_d(0, 19, WS_SCALARS + sc_i * 8)

    # --- Stage 7: Stratified-Cluster Rao-Wu PSU Resampling (B replicates) ---
    asm.ldr(22, 19, WS_B)
    asm.cmp_imm(22, 2)
    asm.b_cond("lo", "_boot_done")

    asm.movz(23, 0)  # rep = 0
    boot_rep = "_boot_rep"
    asm.label(boot_rep)
    asm.cmp(23, 22)
    asm.b_cond("hs", "_boot_summarize")

    # 7a. Zero psu_mult[0..G-1]
    asm.ldr(9, 19, WS_PSU_MULT)
    asm.ldr(10, 19, WS_G)
    asm.ldr_d_lit(0, c_zero)
    z_pm = "_z_pm"
    asm.label(z_pm)
    asm.str_d_post(0, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", z_pm)

    # 7b. Draw m_h = n_h - 1 PSUs with replacement per stratum via SplitMix64
    asm.ldr(9, 19, WS_S_START)
    asm.ldr(10, 19, WS_S_COUNT)
    asm.ldr(11, 19, WS_H)
    asm.ldr(12, 19, WS_PSU_MULT)
    asm.ldr(13, 19, WS_SEED)  # rng_state
    asm.mov_imm64(24, 0x9E3779B97F4A7C15)
    asm.mov_imm64(25, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(26, 0x94D049BB133111EB)

    rw_h = "_rw_h"
    rw_d = "_rw_d"
    asm.label(rw_h)
    asm.ldr_w_post(14, 9, 4)  # st
    asm.ldr_w_post(15, 10, 4)  # cnt (>= 2)
    asm.sub_imm(16, 15, 1)  # draws = cnt - 1
    asm.ucvtf_d_x(0, 15)
    asm.ucvtf_d_x(1, 16)
    asm.fdiv_d(0, 0, 1)  # d0 = scale = cnt / (cnt - 1)
    asm.label(rw_d)
    # SplitMix64 step on x13
    asm.add(13, 13, 24)
    asm.eor_reg_lsr(6, 13, 13, 30)
    asm.mul(6, 6, 25)
    asm.eor_reg_lsr(6, 6, 6, 27)
    asm.mul(6, 6, 26)
    asm.eor_reg_lsr(6, 6, 6, 31)
    # r = x6 % cnt
    asm.udiv(7, 6, 15)
    asm.msub(7, 7, 15, 6)
    asm.add(7, 14, 7)  # psu_idx = st + r
    asm.ldr_d_reg_lsl3(1, 12, 7)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 12, 7)
    asm.subs_imm(16, 16, 1)
    asm.b_cond("ne", rw_d)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", rw_h)
    asm.str(13, 19, WS_SEED)  # persist updated rng_state

    # 7c. Compact active PSU rows into y_act, d_act, lny_act, w_act, wpos_act, X_act
    asm.movz(24, 0)  # n_act = 0
    asm.movz(25, 0)  # g = 0
    asm.ldr(26, 19, WS_G)
    asm.ldr(27, 19, WS_P)
    asm.ldr(28, 19, WS_N_PAD)
    asm.lsl_imm(28, 28, 3)  # col_bytes = N_pad * 8
    asm.ldr_d_lit(7, c_zero)

    cmp_g = "_cmp_g"
    cmp_gnext = "_cmp_gnext"
    asm.label(cmp_g)
    asm.cmp(25, 26)
    asm.b_cond("hs", "_cmp_done")
    asm.ldr(9, 19, WS_PSU_MULT)
    asm.ldr_d_reg_lsl3(0, 9, 25)  # mult
    asm.fcmp_d(0, 7)
    asm.b_cond("gt", "_cmp_active")
    asm.b(cmp_gnext)

    asm.label("_cmp_active")
    asm.ldr(9, 19, WS_P_START)
    asm.ldr_w_reg_lsl2(10, 9, 25)  # rs
    asm.ldr(9, 19, WS_P_COUNT)
    asm.ldr_w_reg_lsl2(11, 9, 25)  # rc_g
    asm.lsl_imm(12, 10, 3)  # rs * 8
    asm.lsl_imm(13, 24, 3)  # n_act * 8

    # Copy y, d, lny, w*mult, wpos for k = 0..rc_g-1
    asm.ldr(0, 19, WS_Y_WORK)
    asm.add(0, 0, 12)
    asm.ldr(1, 19, WS_D_IND)
    asm.add(1, 1, 12)
    asm.ldr(2, 19, WS_LN_Y)
    asm.add(2, 2, 12)
    asm.ldr(3, 19, WS_W_NORM)
    asm.add(3, 3, 12)
    asm.ldr(4, 19, WS_Y_ACT)
    asm.add(4, 4, 13)
    asm.ldr(5, 19, WS_D_ACT)
    asm.add(5, 5, 13)
    asm.ldr(6, 19, WS_LNY_ACT)
    asm.add(6, 6, 13)
    asm.ldr(7, 19, WS_W_ACT)
    asm.add(7, 7, 13)
    asm.ldr(8, 19, WS_WPOS_ACT)
    asm.add(8, 8, 13)
    asm.mov(14, 11)  # rc_g
    cmp_r = "_cmp_r"
    asm.label(cmp_r)
    asm.ldr_d_post(1, 0, 8)  # y
    asm.str_d_post(1, 4, 8)
    asm.ldr_d_post(2, 1, 8)  # d
    asm.str_d_post(2, 5, 8)
    asm.ldr_d_post(3, 2, 8)  # lny
    asm.str_d_post(3, 6, 8)
    asm.ldr_d_post(4, 3, 8)  # w_norm
    asm.fmul_d(4, 4, 0)  # wa = w_norm * mult
    asm.str_d_post(4, 7, 8)
    asm.fmul_d(5, 4, 2)  # wpos_act = wa * d_ind (branchless!)
    asm.str_d_post(5, 8, 8)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", cmp_r)

    # Copy X_work[p][rs..rs+rc_g-1] -> X_act[p][n_act..n_act+rc_g-1] via 32B ldp_q/stp_q
    asm.ldr(0, 19, WS_X_WORK)
    asm.add(0, 0, 12)
    asm.ldr(1, 19, WS_X_ACT)
    asm.add(1, 1, 13)
    asm.movz(14, 0)  # p = 0
    cmp_xp = "_cmp_xp"
    cmp_xk4 = "_cmp_xk4"
    cmp_xk1 = "_cmp_xk1"
    cmp_xk_done = "_cmp_xk_done"
    asm.label(cmp_xp)
    asm.cmp(14, 27)
    asm.b_cond("hs", "_cmp_xdone")
    asm.mov(2, 0)
    asm.mov(3, 1)
    asm.lsr_imm(15, 11, 2)  # quads (4 doubles = 32 B)
    asm.cbz(15, cmp_xk1)
    asm.label(cmp_xk4)
    asm.ldp_q_post(2, 3, 2, 32)
    asm.stp_q_post(2, 3, 3, 32)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", cmp_xk4)
    asm.label(cmp_xk1)
    asm.movz(16, 3)
    asm.and_reg(15, 11, 16)  # remainder 0..3 doubles
    asm.cbz(15, cmp_xk_done)
    cmp_xkr = "_cmp_xkr"
    asm.label(cmp_xkr)
    asm.ldr_post(16, 2, 8)
    asm.str_post(16, 3, 8)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", cmp_xkr)
    asm.label(cmp_xk_done)
    asm.add(0, 0, 28)
    asm.add(1, 1, 28)
    asm.add_imm(14, 14, 1)
    asm.b(cmp_xp)
    asm.label("_cmp_xdone")

    asm.add(24, 24, 11)  # n_act += rc_g
    asm.label(cmp_gnext)
    asm.add_imm(25, 25, 1)
    asm.b(cmp_g)

    asm.label("_cmp_done")
    # Pad odd n_act to n_act_even (x25) with zeros so NEON .2d tail is clean
    asm.add_imm(25, 24, 1)
    asm.movn(9, 1)
    asm.and_reg(25, 25, 9)
    asm.cmp(25, 24)
    asm.b_cond("eq", "_cmp_pad_done")
    asm.ldr_d_lit(0, c_zero)
    for ws_arr in (WS_Y_ACT, WS_D_ACT, WS_LNY_ACT, WS_W_ACT, WS_WPOS_ACT):
        asm.ldr(9, 19, ws_arr)
        asm.str_d_reg_lsl3(0, 9, 24)
    asm.ldr(9, 19, WS_X_ACT)
    asm.lsl_imm(10, 24, 3)
    asm.add(9, 9, 10)
    asm.movz(11, 0)
    pad_x = "_pad_x"
    asm.label(pad_x)
    asm.cmp(11, 27)
    asm.b_cond("hs", "_cmp_pad_done")
    asm.str_d(0, 9, 0)
    asm.add(9, 9, 28)
    asm.add_imm(11, 11, 1)
    asm.b(pad_x)
    asm.label("_cmp_pad_done")

    # 7d. Warm-start rb1 = beta1, rb2 = beta2
    asm.ldr(20, 19, WS_SCRATCH)
    for src_off, dst_off, tag in ((SC_BETA1, SC_RB1, "b1"), (SC_BETA2, SC_RB2, "b2")):
        asm.mov_imm64(9, src_off)
        asm.add(9, 20, 9)
        asm.mov_imm64(10, dst_off)
        asm.add(10, 20, 10)
        asm.mov(11, 27)
        ws_cp = f"_ws_cp_{tag}"
        asm.label(ws_cp)
        asm.ldr_post(12, 9, 8)
        asm.str_post(12, 10, 8)
        asm.subs_imm(11, 11, 1)
        asm.b_cond("ne", ws_cp)

    # 7e. Refit Part 1 Logit on active rows (n_act_even in x25)
    asm.mov_imm64(21, SC_ARGS)
    asm.add(21, 20, 21)
    asm.ldr(9, 19, WS_X_ACT)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_D_ACT)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_W_ACT)
    asm.str(9, 21, 16)
    asm.str(25, 21, 24)  # N_even = n_act_even
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 32)  # stride = N_pad
    asm.str(27, 21, 40)  # P
    asm.mov_imm64(9, SC_RB1)
    asm.add(9, 20, 9)
    asm.str(9, 21, 48)
    asm.ldr(9, 19, WS_ETA1)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_V_BUF)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_VX_TMP)
    asm.str(9, 21, 80)
    asm.str(20, 21, 88)
    asm.mov(0, 21)
    asm.bl("_fit_logit_irls")
    asm.cbz(0, "_err8")

    # 7f. Refit Part 2 Gamma-Log on active rows
    asm.ldr(9, 19, WS_X_ACT)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_Y_ACT)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_LNY_ACT)
    asm.str(9, 21, 16)
    asm.ldr(9, 19, WS_WPOS_ACT)
    asm.str(9, 21, 24)
    asm.str(25, 21, 32)
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 40)
    asm.str(27, 21, 48)
    asm.mov_imm64(9, SC_RB2)
    asm.add(9, 20, 9)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_ETA2)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_VX_TMP)
    asm.str(9, 21, 80)
    asm.str(20, 21, 88)
    asm.movz(9, 0)
    asm.str(9, 21, 96)
    asm.mov(0, 21)
    asm.bl("_fit_gamma_log_irls")
    asm.cbz(0, "_err8")

    # 7g. Compute replicate Combined AMEs (eta1 and eta2 are ALREADY up-to-date from 7e & 7f!)
    asm.ldr(9, 19, WS_X_ACT)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_W_ACT)
    asm.str(9, 21, 8)
    asm.str(25, 21, 16)
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 24)
    asm.str(27, 21, 32)
    asm.ldr(9, 19, WS_BIN_MASK)
    asm.str(9, 21, 40)
    asm.mov_imm64(9, SC_RB1)
    asm.add(9, 20, 9)
    asm.str(9, 21, 48)
    asm.mov_imm64(9, SC_RB2)
    asm.add(9, 20, 9)
    asm.str(9, 21, 56)
    asm.ldr(9, 19, WS_ETA1)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_ETA2)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_V_BUF)
    asm.str(9, 21, 80)
    asm.ldr(9, 19, WS_MU2)
    asm.str(9, 21, 88)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 96)
    asm.mov_imm64(9, SC_RAME)
    asm.add(9, 20, 9)
    asm.str(9, 21, 104)
    asm.add_imm(9, 19, WS_CAT_GROUP)
    asm.str(9, 21, 112)
    asm.ldr(9, 19, WS_LINK_X)
    asm.str(9, 21, 120)
    asm.mov(0, 21)
    asm.bl("_compute_ames")

    # 7g2. Replicate Modified Park slope (WS_ETA2 & WS_MU2 are ALREADY fresh from 7f/7g!)
    asm.ldr(0, 19, WS_WPOS_ACT)
    asm.ldr(1, 19, WS_Y_ACT)
    asm.ldr(2, 19, WS_MU2)
    asm.ldr(3, 19, WS_ETA2)
    asm.ldr(4, 19, WS_V_BUF)
    asm.mov(5, 25)  # n_act_even
    asm.movz(6, 0)  # need_se = 0
    asm.bl("_compute_park")
    asm.cbz(0, "_err8")
    # Store r_park_lambda (d1) directly into boot_store[(3*P)*B + rep]
    asm.ldr(9, 19, WS_BOOT_STORE)
    asm.add(10, 27, 27)
    asm.add(10, 10, 27)  # 3*P
    asm.mul(10, 10, 22)  # 3*P*B
    asm.add(10, 10, 23)  # + rep
    asm.str_d_reg_lsl3(1, 9, 10)

    # 7g3. Replicate Pregibon Link Test quadratic coefficient (warm-started from full link_beta!)
    asm.ldr(9, 19, WS_ETA2)
    asm.ldr(10, 19, WS_LINK_X)
    asm.ldr(11, 19, WS_N_PAD)
    asm.lsl_imm(12, 11, 3)  # stride_bytes = N_pad * 8
    asm.add(13, 10, 12)  # col 1
    asm.add(14, 13, 12)  # col 2
    asm.lsr_imm(11, 25, 1)  # n_act_even / 2
    asm.ldr_q_lit(1, c_one2)
    rlx_loop = "_rlx_loop"
    asm.label(rlx_loop)
    asm.ldr_q_post(0, 9, 16)
    asm.str_q_post(1, 10, 16)
    asm.str_q_post(0, 13, 16)
    asm.fmul_2d(2, 0, 0)
    asm.str_q_post(2, 14, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", rlx_loop)

    asm.mov_imm64(9, SC_LINK_BETA)
    asm.add(9, 20, 9)
    asm.mov_imm64(10, SC_RLINK_BETA)
    asm.add(10, 20, 10)
    for lb_off in (0, 8, 16):
        asm.ldr(11, 9, lb_off)
        asm.str(11, 10, lb_off)

    asm.ldr(9, 19, WS_LINK_X)
    asm.str(9, 21, 0)
    asm.ldr(9, 19, WS_Y_ACT)
    asm.str(9, 21, 8)
    asm.ldr(9, 19, WS_LNY_ACT)
    asm.str(9, 21, 16)
    asm.ldr(9, 19, WS_WPOS_ACT)
    asm.str(9, 21, 24)
    asm.str(25, 21, 32)  # n_act_even
    asm.ldr(9, 19, WS_N_PAD)
    asm.str(9, 21, 40)  # stride = N_pad
    asm.movz(9, 3)
    asm.str(9, 21, 48)
    asm.str(10, 21, 56)  # rlink_beta
    asm.ldr(9, 19, WS_V_BUF)
    asm.str(9, 21, 64)
    asm.ldr(9, 19, WS_R_BUF)
    asm.str(9, 21, 72)
    asm.ldr(9, 19, WS_VX_TMP)
    asm.str(9, 21, 80)
    asm.str(20, 21, 88)
    asm.movz(9, 0)
    asm.str(9, 21, 96)
    asm.mov(0, 21)
    asm.bl("_fit_gamma_log_irls")
    asm.cbz(0, "_err8")
    # Store rlink_beta[2] directly into boot_store[(3*P + 1)*B + rep]
    asm.mov_imm64(10, SC_RLINK_BETA)
    asm.add(10, 20, 10)
    asm.ldr_d(0, 10, 16)
    asm.ldr(9, 19, WS_BOOT_STORE)
    asm.add(11, 27, 27)
    asm.add(11, 11, 27)
    asm.add_imm(11, 11, 1)  # 3*P + 1
    asm.mul(11, 11, 22)  # (3*P+1)*B
    asm.add(11, 11, 23)  # + rep
    asm.str_d_reg_lsl3(0, 9, 11)

    # 7h. Store rb1, rb2, rame into boot_store[(block*P + p)*B + rep]
    asm.ldr(9, 19, WS_BOOT_STORE)
    asm.mov_imm64(10, SC_RB1)
    asm.add(10, 20, 10)
    asm.mov_imm64(11, SC_RB2)
    asm.add(11, 20, 11)
    asm.mov_imm64(12, SC_RAME)
    asm.add(12, 20, 12)
    asm.mul(13, 27, 22)  # P * B
    asm.movz(14, 0)  # p = 0
    bs_st = "_bs_st"
    asm.label(bs_st)
    asm.cmp(14, 27)
    asm.b_cond("hs", "_bs_st_done")
    asm.mul(15, 14, 22)
    asm.add(15, 15, 23)  # p*B + rep
    asm.ldr_d_reg_lsl3(0, 10, 14)
    asm.str_d_reg_lsl3(0, 9, 15)
    asm.add(15, 15, 13)  # (P+p)*B + rep
    asm.ldr_d_reg_lsl3(0, 11, 14)
    asm.str_d_reg_lsl3(0, 9, 15)
    asm.add(15, 15, 13)  # (2*P+p)*B + rep
    asm.ldr_d_reg_lsl3(0, 12, 14)
    asm.str_d_reg_lsl3(0, 9, 15)
    asm.add_imm(14, 14, 1)
    asm.b(bs_st)
    asm.label("_bs_st_done")

    asm.add_imm(23, 23, 1)
    asm.b(boot_rep)

    # 7i. Summarize all 3*P bootstrap columns directly into out_buf + 240 + 3*P*8 ..
    asm.label("_boot_summarize")
    asm.ldr(24, 19, WS_P)
    asm.ldr(25, 19, WS_BOOT_STORE)
    asm.ldr(26, 19, WS_OUT_BUF)
    asm.add_imm(26, 26, 240)
    asm.lsl_imm(27, 24, 3)  # P * 8 bytes
    # Out offsets for blocks 0 (beta1), 1 (beta2), 2 (ame):
    # block b_idx starts at out_buf + 240 + (3 + 3*b_idx) * P * 8
    # se = base, lo = base + P*8, hi = base + 2*P*8
    asm.movz(20, 0)  # b_idx = 0..2
    bs_blk = "_bs_blk"
    bs_p = "_bs_p"
    asm.label(bs_blk)
    asm.cmp_imm(20, 3)
    asm.b_cond("hs", "_boot_diag_sum")
    asm.movz(21, 0)  # p = 0
    asm.label(bs_p)
    asm.cmp(21, 24)
    asm.b_cond("hs", "_bs_blk_next")
    # col ptr = boot_store + ((b_idx * P + p) * B) * 8
    asm.mul(9, 20, 24)
    asm.add(9, 9, 21)
    asm.mul(9, 9, 22)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 25, 9)  # arr
    asm.mov(1, 22)  # B
    # dst base = (out_buf + 240) + (3 + 3*b_idx)*P*8 + p*8
    asm.add(10, 20, 20)
    asm.add(10, 10, 20)
    asm.add_imm(10, 10, 3)  # 3 + 3*b_idx
    asm.mul(10, 10, 27)
    asm.add(10, 26, 10)
    asm.lsl_imm(11, 21, 3)
    asm.add(2, 10, 11)  # se_ptr
    asm.add(3, 2, 27)  # lo_ptr
    asm.add(4, 3, 27)  # hi_ptr
    asm.bl("_summarize_boot")
    asm.add_imm(21, 21, 1)
    asm.b(bs_p)
    asm.label("_bs_blk_next")
    asm.add_imm(20, 20, 1)
    asm.b(bs_blk)

    # Summarize Park lambda (col 3*P) and Pregibon link_b2 (col 3*P+1) into WS_SCALARS[16..21]
    asm.label("_boot_diag_sum")
    asm.add(9, 24, 24)
    asm.add(9, 9, 24)  # 3*P
    asm.mul(9, 9, 22)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 25, 9)  # park col
    asm.mov(1, 22)
    asm.add_imm(2, 19, WS_SCALARS + 16 * 8)
    asm.add_imm(3, 19, WS_SCALARS + 17 * 8)
    asm.add_imm(4, 19, WS_SCALARS + 18 * 8)
    asm.bl("_summarize_boot")

    asm.add(9, 24, 24)
    asm.add(9, 9, 24)
    asm.add_imm(9, 9, 1)  # 3*P + 1
    asm.mul(9, 9, 22)
    asm.lsl_imm(9, 9, 3)
    asm.add(0, 25, 9)  # link_b2 col
    asm.mov(1, 22)
    asm.add_imm(2, 19, WS_SCALARS + 19 * 8)
    asm.add_imm(3, 19, WS_SCALARS + 20 * 8)
    asm.add_imm(4, 19, WS_SCALARS + 21 * 8)
    asm.bl("_summarize_boot")

    asm.label("_boot_done")

    # =========================================================================
    # COMPUTE-ONLY TIMER STOP
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, 19, WS_T0)
    asm.sub(9, 9, 10)
    asm.str(9, 19, WS_TICKS)

    # =========================================================================
    # SERIALIZE TWPMOT02 OUTPUT, VALIDATE ALL FINITE (0x7FF), & TOCTOU-FREE WRITE
    # =========================================================================
    asm.ldr(20, 19, WS_OUT_BUF)
    asm.mov_imm64(9, MAGIC_OUT)
    asm.str(9, 20, 0)
    asm.ldr(9, 19, WS_N)
    asm.str(9, 20, 8)
    asm.ldr(9, 19, WS_P)
    asm.str(9, 20, 16)
    asm.ldr(9, 19, WS_B)
    asm.str(9, 20, 24)
    asm.ldr(9, 19, WS_CNTFRQ)
    asm.str(9, 20, 32)
    asm.ldr(9, 19, WS_TICKS)
    asm.str(9, 20, 40)
    asm.ldr(9, 19, WS_ITERS)
    asm.str(9, 20, 48)
    asm.ldr(9, 19, WS_N_POS)
    asm.str(9, 20, 56)

    # Copy 22 scalar diagnostics (WS_SCALARS -> out_buf + 64)
    asm.add_imm(9, 19, WS_SCALARS)
    asm.add_imm(10, 20, 64)
    asm.movz(11, 22)
    cp_sc = "_cp_sc"
    asm.label(cp_sc)
    asm.ldr_post(12, 9, 8)
    asm.str_post(12, 10, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", cp_sc)

    # Copy beta1, beta2, ame -> out_buf + 240
    asm.ldr(21, 19, WS_SCRATCH)
    asm.ldr(22, 19, WS_P)
    asm.add_imm(10, 20, 240)
    for sc_off, tag in ((SC_BETA1, "o1"), (SC_BETA2, "o2"), (SC_AME, "o3")):
        asm.mov_imm64(9, sc_off)
        asm.add(9, 21, 9)
        asm.mov(11, 22)
        cp_v = f"_cp_{tag}"
        asm.label(cp_v)
        asm.ldr_post(12, 9, 8)
        asm.str_post(12, 10, 8)
        asm.subs_imm(11, 11, 1)
        asm.b_cond("ne", cp_v)

    # Mandatory post-compute IEEE-754 0x7FF finiteness sweep over ALL 22 + 12*P output doubles!
    # Runs BEFORE opening output file so degenerate outputs NEVER touch disk (exit 8).
    asm.mov_imm64(15, 0x7FF0000000000000)
    asm.add_imm(9, 20, 64)
    asm.movz(10, 12)
    asm.mul(11, 22, 10)
    asm.add_imm(11, 11, 22)  # total_doubles = 22 + 12*P
    out_fin = "_out_fin"
    asm.label(out_fin)
    asm.ldr_post(12, 9, 8)
    _emit_check_f64_finite_reg(asm, 12, "_err8", 15)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", out_fin)

    # Write output file with TOCTOU-free (st_dev, st_ino) guard before ftruncate
    asm.movz(9, 96)
    asm.mul(2, 22, 9)
    asm.add_imm(2, 2, 240)  # total_len = 240 + 12*P*8
    asm.ldr(0, 19, WS_OUT_PATH)
    asm.mov(1, 20)
    asm.ldr(3, 19, WS_IN_DEV)
    asm.ldr(4, 19, WS_IN_INO)
    asm.bl("_write_file_no_alias")

    # Concise stdout receipt via direct SYS_write
    emit_write_literal(asm, "_msg_hdr", b"twopm_arm64 N=")
    asm.ldr(0, 19, WS_N)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_p", b" P=")
    asm.ldr(0, 19, WS_P)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_b", b" B=")
    asm.ldr(0, 19, WS_B)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_pk", b" park_lambda=")
    asm.ldr_d(0, 19, WS_SCALARS + 4 * 8)
    asm.bl("_print_f64")
    emit_write_literal(asm, "_msg_tk", b" ticks=")
    asm.ldr(0, 19, WS_TICKS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_nl", b"\n")
    emit_exit(asm, 0)

    # Deterministic error exits
    asm.label("_err3")
    emit_exit(asm, 3)
    asm.label("_err7")
    emit_exit(asm, 7)
    asm.label("_err8")
    emit_exit(asm, 8)

    # =========================================================================
    # SUBROUTINES
    # =========================================================================
    emit_streq_subroutine(asm)
    emit_open_read_private_subroutine(asm)
    emit_write_file_no_alias_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_exp_2d_subroutine(asm, exp_labels)
    emit_ln_2d_subroutine(asm)
    emit_cholesky_factor(asm)
    emit_cholesky_solve(asm)
    emit_compute_eta(asm)
    emit_compute_grad(asm)
    emit_build_weighted_xtx(asm)
    emit_eval_logit_ll_and_p(asm, exp_labels)
    emit_eval_gamma_dev_and_r(asm, exp_labels)
    emit_fit_logit_irls(asm)
    emit_fit_gamma_log_irls(asm)
    emit_compute_park(asm)
    emit_compute_ames(asm, exp_labels)
    emit_heapsort_and_summarize_boot(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="twopm_arm64")
    print(
        f"Built {out_path.relative_to(ROOT)}: {info['total_bytes']:,} B "
        f"(code={info['code_bytes']:,} B, {info['instruction_count']:,} insns, "
        f"rodata={info['rodata_bytes']:,} B, sha256={info['sha256'][:16]}...)"
    )
    return info


if __name__ == "__main__":
    build_twopm_binary()
