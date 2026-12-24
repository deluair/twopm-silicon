"""Raw ARM64+NEON 128-bit FP64 numerical kernels for twopm-silicon.

Subroutines emitted (all zero libc/libm, zero x18, zero NaN-swallowing fmaxnm/fminnm,
zero unordered b.lt/b.le after fcmp):
  - _cholesky_factor(H, L, P) -> ok
  - _cholesky_solve(L, rhs, dst, P)
  - _compute_eta(X_col, N_even, stride, P, beta, eta_buf)            [4-col blocked NEON .2d]
  - _compute_grad(X_col, r_buf, N_even, stride, P, g_out)            [4-col blocked NEON .2d]
  - _build_weighted_xtx(X_col, wt, vx_tmp, N_even, stride, P, H_out) [4-col 2x-unrolled NEON .2d]
  - _eval_logit_ll_and_p(...)                                        [fused exp_2d + ln_2d + bsl]
  - _eval_gamma_dev_and_r(...)                                       [zero-division exp_2d(-eta)]
  - _fit_logit_irls(...)                                             [damped Newton-Raphson IRLS]
  - _fit_gamma_log_irls(...)                                         [Gamma-Log IRLS, single Cholesky]
  - _compute_park(...)                                               [vectorized NEON Modified Park]
  - _compute_ames(...)                                               [cont + bin + cat-group AMEs]
  - _heapsort_f64(arr, n) & _summarize_boot(arr, B, se, lo, hi)      [exact ddof=1 SD + 95% CIs]
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.math_neon import emit_exp_2d_inline_hoisted, emit_exp_2d_preload_regs


def _emit_is_finite_d0(asm: Arm64Asm, fail_label: str, tmp1: int = 9, tmp2: int = 10) -> None:
    """Branch to fail_label if d0 is NaN or +/-Inf (exact IEEE-754 exponent mask 0x7FF)."""
    asm.fmov_x_d(tmp1, 0)
    asm.mov_imm64(tmp2, 0x7FF0000000000000)
    asm.and_reg(tmp1, tmp1, tmp2)
    asm.cmp(tmp1, tmp2)
    asm.b_cond("eq", fail_label)


def emit_cholesky_factor(asm: Arm64Asm, fn_label: str = "_cholesky_factor") -> None:
    """Factor symmetric P x P matrix H into lower-triangular L (H = L L^T).

    Input:  x0 = H_ptr, x1 = L_ptr, x2 = P
    Output: x0 = 1 if SPD (all diag^2 > 1e-14 and finite), 0 otherwise.
    Preserves x19-x28, FP, LR.
    """
    c_eps = asm.add_f64_const(f"{fn_label}_eps", 1e-14)
    c_zero = asm.add_f64_const(f"{fn_label}_zero", 0.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)

    asm.mov(19, 0)  # H
    asm.mov(20, 1)  # L
    asm.mov(21, 2)  # P

    # Zero L[0 .. P*P-1]
    asm.mul(9, 21, 21)
    asm.ldr_d_lit(0, c_zero)
    asm.mov(10, 20)
    z_loop = f"{fn_label}_zloop"
    asm.label(z_loop)
    asm.str_d_post(0, 10, 8)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", z_loop)

    # for i in 0..P-1:
    asm.movz(11, 0)  # i
    i_loop = f"{fn_label}_iloop"
    j_loop = f"{fn_label}_jloop"
    k_loop = f"{fn_label}_kloop"
    k_done = f"{fn_label}_kdone"
    diag_br = f"{fn_label}_diag"
    j_next = f"{fn_label}_jnext"
    fail_lbl = f"{fn_label}_fail"
    ok_lbl = f"{fn_label}_ok"

    asm.label(i_loop)
    asm.cmp(11, 21)
    asm.b_cond("hs", ok_lbl)

    asm.mul(22, 11, 21)  # row_i = i * P
    asm.movz(12, 0)  # j = 0
    asm.label(j_loop)
    asm.cmp(12, 11)
    asm.b_cond("hi", f"{fn_label}_inext")

    # s = H[i*P + j]
    asm.add(13, 22, 12)
    asm.ldr_d_reg_lsl3(0, 19, 13)  # d0 = s

    # for k in 0..j-1: s -= L[i*P + k] * L[j*P + k]
    asm.cbz(12, k_done)
    asm.mul(14, 12, 21)  # row_j = j * P
    asm.movz(15, 0)  # k = 0
    asm.label(k_loop)
    asm.add(6, 22, 15)
    asm.add(7, 14, 15)
    asm.ldr_d_reg_lsl3(1, 20, 6)
    asm.ldr_d_reg_lsl3(2, 20, 7)
    asm.fmsub_d(0, 1, 2, 0)  # d0 = d0 - d1 * d2
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 12)
    asm.b_cond("lo", k_loop)

    asm.label(k_done)
    asm.cmp(11, 12)
    asm.b_cond("eq", diag_br)

    # Off-diagonal: L[i*P + j] = s / L[j*P + j]
    asm.mul(14, 12, 21)
    asm.add(14, 14, 12)
    asm.ldr_d_reg_lsl3(1, 20, 14)
    asm.fdiv_d(0, 0, 1)
    asm.add(13, 22, 12)
    asm.str_d_reg_lsl3(0, 20, 13)
    asm.b(j_next)

    # Diagonal: check finite and s > 1e-14
    asm.label(diag_br)
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.ldr_d_lit(1, c_eps)
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", f"{fn_label}_diag_ok")
    asm.b(fail_lbl)
    asm.label(f"{fn_label}_diag_ok")
    asm.fsqrt_d(0, 0)
    asm.add(13, 22, 12)
    asm.str_d_reg_lsl3(0, 20, 13)

    asm.label(j_next)
    asm.add_imm(12, 12, 1)
    asm.b(j_loop)

    asm.label(f"{fn_label}_inext")
    asm.add_imm(11, 11, 1)
    asm.b(i_loop)

    asm.label(ok_lbl)
    asm.movz(0, 1)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_cholesky_solve(asm: Arm64Asm, fn_label: str = "_cholesky_solve") -> None:
    """Solve (L L^T) x = rhs via forward + backward substitution.

    Input:  x0 = L_ptr, x1 = rhs_ptr, x2 = dst_ptr (may alias rhs_ptr), x3 = P (<= 32)
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 256)  # tmp[32] on stack
    asm.add_imm(15, SP, 0)  # x15 = &tmp[0] (safe SP-to-GP move via ADD immediate)

    # Forward solve: L y = rhs -> tmp[0..P-1]
    asm.movz(9, 0)  # i = 0
    fwd_i = f"{fn_label}_fwd_i"
    fwd_k = f"{fn_label}_fwd_k"
    fwd_kd = f"{fn_label}_fwd_kd"
    fwd_done = f"{fn_label}_fwd_done"

    asm.label(fwd_i)
    asm.cmp(9, 3)
    asm.b_cond("hs", fwd_done)
    asm.ldr_d_reg_lsl3(0, 1, 9)  # s = rhs[i]
    asm.mul(10, 9, 3)  # row_i = i * P
    asm.cbz(9, fwd_kd)
    asm.movz(11, 0)  # k = 0
    asm.label(fwd_k)
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(1, 0, 12)  # L[i*P + k]
    asm.ldr_d_reg_lsl3(2, 15, 11)  # tmp[k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 9)
    asm.b_cond("lo", fwd_k)

    asm.label(fwd_kd)
    asm.add(12, 10, 9)
    asm.ldr_d_reg_lsl3(1, 0, 12)  # L[i*P + i]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 15, 9)
    asm.add_imm(9, 9, 1)
    asm.b(fwd_i)

    # Backward solve: L^T x = tmp -> dst[0..P-1]
    asm.label(fwd_done)
    asm.mov(9, 3)  # ii = P down to 1
    bwd_i = f"{fn_label}_bwd_i"
    bwd_k = f"{fn_label}_bwd_k"
    bwd_kd = f"{fn_label}_bwd_kd"
    bwd_done = f"{fn_label}_bwd_done"

    asm.label(bwd_i)
    asm.cbz(9, bwd_done)
    asm.sub_imm(9, 9, 1)  # i = ii - 1
    asm.ldr_d_reg_lsl3(0, 15, 9)  # s = tmp[i]

    asm.add_imm(11, 9, 1)  # k = i + 1
    asm.label(bwd_k)
    asm.cmp(11, 3)
    asm.b_cond("hs", bwd_kd)
    asm.mul(12, 11, 3)
    asm.add(12, 12, 9)
    asm.ldr_d_reg_lsl3(1, 0, 12)  # L[k*P + i]
    asm.ldr_d_reg_lsl3(2, 2, 11)  # dst[k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b(bwd_k)

    asm.label(bwd_kd)
    asm.mul(12, 9, 3)
    asm.add(12, 12, 9)
    asm.ldr_d_reg_lsl3(1, 0, 12)  # L[i*P + i]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 2, 9)
    asm.b(bwd_i)

    asm.label(bwd_done)
    asm.add_imm(SP, SP, 256)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_eta(asm: Arm64Asm, fn_label: str = "_compute_eta") -> None:
    """4-column-blocked NEON .2d matrix-vector product: eta[0..N_even-1] = X_col * beta.

    Input: x0 = X_col, x1 = N_even, x2 = stride (doubles), x3 = P (>= 2), x4 = beta, x5 = eta_buf
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)

    asm.lsl_imm(19, 2, 3)  # col_bytes = stride * 8
    asm.movz(6, 0)  # p = 0

    # First block: initialize eta_buf (either 4 cols if P >= 4, else 1 col)
    asm.cmp_imm(3, 4)
    init1_lbl = f"{fn_label}_init1"
    loop4_hdr = f"{fn_label}_loop4_hdr"
    asm.b_cond("lo", init1_lbl)

    # Init with first 4 columns
    asm.ldr_d(0, 4, 0)
    asm.dup_2d_elem0(16, 0)
    asm.ldr_d(0, 4, 8)
    asm.dup_2d_elem0(17, 0)
    asm.ldr_d(0, 4, 16)
    asm.dup_2d_elem0(18, 0)
    asm.ldr_d(0, 4, 24)
    asm.dup_2d_elem0(19, 0)

    asm.mov(7, 0)  # x0_ptr
    asm.add(8, 7, 19)  # x1_ptr
    asm.add(9, 8, 19)  # x2_ptr
    asm.add(10, 9, 19)  # x3_ptr
    asm.mov(11, 5)  # eta_ptr
    asm.lsr_imm(12, 1, 2)  # quads = N_even / 4
    init4_loop = f"{fn_label}_init4_loop"
    init4_tail = f"{fn_label}_init4_tail"
    asm.cbz(12, init4_tail)
    asm.label(init4_loop)
    asm.ldp_q_post(0, 1, 7, 32)
    asm.ldp_q_post(2, 3, 8, 32)
    asm.fmul_2d(4, 16, 0)
    asm.fmul_2d(5, 16, 1)
    asm.fmla_2d(4, 17, 2)
    asm.fmla_2d(5, 17, 3)
    asm.ldp_q_post(0, 1, 9, 32)
    asm.ldp_q_post(2, 3, 10, 32)
    asm.fmla_2d(4, 18, 0)
    asm.fmla_2d(5, 18, 1)
    asm.fmla_2d(4, 19, 2)
    asm.fmla_2d(5, 19, 3)
    asm.stp_q_post(4, 5, 11, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", init4_loop)
    asm.label(init4_tail)
    asm.tbz(1, 1, f"{fn_label}_init4_done")
    asm.ldr_q(0, 7, 0)
    asm.ldr_q(1, 8, 0)
    asm.ldr_q(2, 9, 0)
    asm.ldr_q(3, 10, 0)
    asm.fmul_2d(4, 16, 0)
    asm.fmla_2d(4, 17, 1)
    asm.fmla_2d(4, 18, 2)
    asm.fmla_2d(4, 19, 3)
    asm.str_q(4, 11, 0)
    asm.label(f"{fn_label}_init4_done")
    asm.movz(6, 4)
    asm.b(loop4_hdr)

    # Init with 1 column (for P == 2 or 3, e.g. Pregibon Link Test)
    asm.label(init1_lbl)
    asm.ldr_d(0, 4, 0)
    asm.dup_2d_elem0(16, 0)
    asm.mov(7, 0)
    asm.mov(11, 5)
    asm.lsr_imm(12, 1, 1)
    init1_loop = f"{fn_label}_init1_loop"
    asm.label(init1_loop)
    asm.ldr_q_post(0, 7, 16)
    asm.fmul_2d(4, 16, 0)
    asm.str_q_post(4, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", init1_loop)
    asm.movz(6, 1)

    # Subsequent 4-column blocks: while p + 4 <= P
    tail1_hdr = f"{fn_label}_tail1_hdr"
    asm.label(loop4_hdr)
    asm.add_imm(13, 6, 4)
    asm.cmp(13, 3)
    asm.b_cond("hi", tail1_hdr)

    asm.lsl_imm(14, 6, 3)
    asm.add(14, 4, 14)  # &beta[p]
    asm.ldr_d(0, 14, 0)
    asm.dup_2d_elem0(16, 0)
    asm.ldr_d(0, 14, 8)
    asm.dup_2d_elem0(17, 0)
    asm.ldr_d(0, 14, 16)
    asm.dup_2d_elem0(18, 0)
    asm.ldr_d(0, 14, 24)
    asm.dup_2d_elem0(19, 0)

    asm.mul(15, 6, 19)
    asm.add(7, 0, 15)
    asm.add(8, 7, 19)
    asm.add(9, 8, 19)
    asm.add(10, 9, 19)
    asm.mov(11, 5)
    asm.lsr_imm(12, 1, 2)
    add4_loop = f"{fn_label}_add4_loop"
    add4_tail = f"{fn_label}_add4_tail"
    asm.cbz(12, add4_tail)
    asm.label(add4_loop)
    asm.ldp_q(4, 5, 11, 0)
    asm.ldp_q_post(0, 1, 7, 32)
    asm.ldp_q_post(2, 3, 8, 32)
    asm.fmla_2d(4, 16, 0)
    asm.fmla_2d(5, 16, 1)
    asm.fmla_2d(4, 17, 2)
    asm.fmla_2d(5, 17, 3)
    asm.ldp_q_post(0, 1, 9, 32)
    asm.ldp_q_post(2, 3, 10, 32)
    asm.fmla_2d(4, 18, 0)
    asm.fmla_2d(5, 18, 1)
    asm.fmla_2d(4, 19, 2)
    asm.fmla_2d(5, 19, 3)
    asm.stp_q_post(4, 5, 11, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", add4_loop)
    asm.label(add4_tail)
    asm.tbz(1, 1, f"{fn_label}_add4_done")
    asm.ldr_q(4, 11, 0)
    asm.ldr_q(0, 7, 0)
    asm.ldr_q(1, 8, 0)
    asm.ldr_q(2, 9, 0)
    asm.ldr_q(3, 10, 0)
    asm.fmla_2d(4, 16, 0)
    asm.fmla_2d(4, 17, 1)
    asm.fmla_2d(4, 18, 2)
    asm.fmla_2d(4, 19, 3)
    asm.str_q(4, 11, 0)
    asm.label(f"{fn_label}_add4_done")
    asm.add_imm(6, 6, 4)
    asm.b(loop4_hdr)

    # Remaining columns 1 at a time
    done_lbl = f"{fn_label}_done"
    asm.label(tail1_hdr)
    asm.cmp(6, 3)
    asm.b_cond("hs", done_lbl)
    asm.ldr_d_reg_lsl3(0, 4, 6)
    asm.dup_2d_elem0(16, 0)
    asm.mul(15, 6, 19)
    asm.add(7, 0, 15)
    asm.mov(11, 5)
    asm.lsr_imm(12, 1, 1)
    add1_loop = f"{fn_label}_add1_loop"
    asm.label(add1_loop)
    asm.ldr_q(4, 11, 0)
    asm.ldr_q_post(0, 7, 16)
    asm.fmla_2d(4, 16, 0)
    asm.str_q_post(4, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", add1_loop)
    asm.add_imm(6, 6, 1)
    asm.b(tail1_hdr)

    asm.label(done_lbl)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_grad(asm: Arm64Asm, fn_label: str = "_compute_grad") -> None:
    """4-column-blocked NEON .2d gradient: g[0..P-1] = X_col^T * r_buf.

    Input: x0 = X_col, x1 = r_buf, x2 = N_even, x3 = stride, x4 = P, x5 = g_out
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)

    asm.lsl_imm(19, 3, 3)  # col_bytes = stride * 8
    asm.movz(6, 0)  # p = 0

    loop4_hdr = f"{fn_label}_loop4_hdr"
    tail1_hdr = f"{fn_label}_tail1_hdr"
    done_lbl = f"{fn_label}_done"

    asm.label(loop4_hdr)
    asm.add_imm(13, 6, 4)
    asm.cmp(13, 4)
    asm.b_cond("hi", tail1_hdr)

    asm.mul(15, 6, 19)
    asm.add(7, 0, 15)
    asm.add(8, 7, 19)
    asm.add(9, 8, 19)
    asm.add(10, 9, 19)
    asm.mov(11, 1)  # r_ptr
    asm.lsr_imm(12, 2, 2)  # quads = N_even / 4

    for vr in range(16, 24):
        asm.movi_v16b(vr, 0)
    g4_loop = f"{fn_label}_g4_loop"
    g4_tail = f"{fn_label}_g4_tail"
    asm.cbz(12, g4_tail)
    asm.label(g4_loop)
    asm.ldp_q_post(0, 1, 11, 32)  # r[i..i+1], r[i+2..i+3]
    asm.ldp_q_post(2, 3, 7, 32)
    asm.ldp_q_post(4, 5, 8, 32)
    asm.fmla_2d(16, 0, 2)
    asm.fmla_2d(20, 1, 3)
    asm.fmla_2d(17, 0, 4)
    asm.fmla_2d(21, 1, 5)
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d(18, 0, 2)
    asm.fmla_2d(22, 1, 3)
    asm.fmla_2d(19, 0, 4)
    asm.fmla_2d(23, 1, 5)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", g4_loop)

    asm.label(g4_tail)
    asm.tbz(2, 1, f"{fn_label}_g4_done")
    asm.ldr_q(0, 11, 0)
    asm.ldr_q(2, 7, 0)
    asm.ldr_q(3, 8, 0)
    asm.ldr_q(4, 9, 0)
    asm.ldr_q(5, 10, 0)
    asm.fmla_2d(16, 0, 2)
    asm.fmla_2d(17, 0, 3)
    asm.fmla_2d(18, 0, 4)
    asm.fmla_2d(19, 0, 5)

    asm.label(f"{fn_label}_g4_done")
    asm.fadd_2d(16, 16, 20)
    asm.fadd_2d(17, 17, 21)
    asm.fadd_2d(18, 18, 22)
    asm.fadd_2d(19, 19, 23)
    asm.faddp_d(0, 16)
    asm.faddp_d(1, 17)
    asm.faddp_d(2, 18)
    asm.faddp_d(3, 19)
    asm.lsl_imm(14, 6, 3)
    asm.add(14, 5, 14)
    asm.str_d(0, 14, 0)
    asm.str_d(1, 14, 8)
    asm.str_d(2, 14, 16)
    asm.str_d(3, 14, 24)
    asm.add_imm(6, 6, 4)
    asm.b(loop4_hdr)

    asm.label(tail1_hdr)
    asm.cmp(6, 4)
    asm.b_cond("hs", done_lbl)
    asm.mul(15, 6, 19)
    asm.add(7, 0, 15)
    asm.mov(11, 1)
    asm.lsr_imm(12, 2, 1)
    asm.movi_v16b(16, 0)
    g1_loop = f"{fn_label}_g1_loop"
    asm.label(g1_loop)
    asm.ldr_q_post(4, 11, 16)
    asm.ldr_q_post(0, 7, 16)
    asm.fmla_2d(16, 4, 0)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", g1_loop)
    asm.faddp_d(0, 16)
    asm.str_d_reg_lsl3(0, 5, 6)
    asm.add_imm(6, 6, 1)
    asm.b(tail1_hdr)

    asm.label(done_lbl)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_build_weighted_xtx(asm: Arm64Asm, fn_label: str = "_build_weighted_xtx") -> None:
    """4-column-blocked, 2x-unrolled NEON .2d Fisher matrix: H[a,b] = sum_i wt[i]*X[a,i]*X[b,i].

    Input:
      x0 = X_col, x1 = wt, x2 = vx_tmp, x3 = N_even, x4 = stride, x5 = P, x6 = H_out
    Preserves x19-x28, FP, LR.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)  # X_col
    asm.mov(20, 1)  # wt
    asm.mov(21, 2)  # vx_tmp
    asm.mov(22, 3)  # N_even
    asm.lsl_imm(23, 4, 3)  # col_bytes = stride * 8
    asm.mov(24, 5)  # P
    # x6 stays H_out (never clobbered by loops below -> save in x17? No, keep x6 untouched!)

    asm.movz(15, 0)  # a = 0
    a_loop = f"{fn_label}_aloop"
    b4_hdr = f"{fn_label}_b4_hdr"
    b1_hdr = f"{fn_label}_b1_hdr"
    a_next = f"{fn_label}_anext"
    done_lbl = f"{fn_label}_done"

    asm.label(a_loop)
    asm.cmp(15, 24)
    asm.b_cond("hs", done_lbl)

    # vx_tmp[0..N_even-1] = wt * X[a]
    asm.mul(7, 15, 23)
    asm.add(7, 19, 7)  # xa_ptr
    asm.mov(8, 20)  # wt_ptr
    asm.mov(9, 21)  # vx_ptr
    asm.lsr_imm(10, 22, 1)  # pairs = N_even / 2
    vx_loop = f"{fn_label}_vx_loop"
    asm.label(vx_loop)
    asm.ldr_q_post(0, 8, 16)
    asm.ldr_q_post(1, 7, 16)
    asm.fmul_2d(0, 0, 1)
    asm.str_q_post(0, 9, 16)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", vx_loop)

    asm.mov(14, 15)  # b = a

    # 4-column blocked loop: while b + 4 <= P (2x unrolled in i: 8 NEON .2d accumulators v16..v23)
    asm.label(b4_hdr)
    asm.add_imm(7, 14, 4)
    asm.cmp(7, 24)
    asm.b_cond("hi", b1_hdr)

    asm.mul(7, 14, 23)
    asm.add(7, 19, 7)  # xb0
    asm.add(8, 7, 23)  # xb1
    asm.add(9, 8, 23)  # xb2
    asm.add(10, 9, 23)  # xb3
    asm.mov(11, 21)  # vx_ptr
    asm.lsr_imm(12, 22, 2)  # quads = N_even / 4

    for vr in range(16, 24):
        asm.movi_v16b(vr, 0)

    q4_loop = f"{fn_label}_q4_loop"
    q4_tail = f"{fn_label}_q4_tail"
    asm.cbz(12, q4_tail)
    asm.label(q4_loop)
    asm.ldp_q_post(0, 1, 11, 32)  # v0 = vx[i..i+1], v1 = vx[i+2..i+3]
    asm.ldp_q_post(2, 3, 7, 32)
    asm.ldp_q_post(4, 5, 8, 32)
    asm.fmla_2d(16, 0, 2)
    asm.fmla_2d(20, 1, 3)
    asm.fmla_2d(17, 0, 4)
    asm.fmla_2d(21, 1, 5)
    asm.ldp_q_post(2, 3, 9, 32)
    asm.ldp_q_post(4, 5, 10, 32)
    asm.fmla_2d(18, 0, 2)
    asm.fmla_2d(22, 1, 3)
    asm.fmla_2d(19, 0, 4)
    asm.fmla_2d(23, 1, 5)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", q4_loop)

    # Optional remaining 2-element pair if (N_even & 2) != 0
    asm.label(q4_tail)
    asm.tbz(22, 1, f"{fn_label}_q4_store")
    asm.ldr_q(0, 11, 0)
    asm.ldr_q(2, 7, 0)
    asm.ldr_q(3, 8, 0)
    asm.ldr_q(4, 9, 0)
    asm.ldr_q(5, 10, 0)
    asm.fmla_2d(16, 0, 2)
    asm.fmla_2d(17, 0, 3)
    asm.fmla_2d(18, 0, 4)
    asm.fmla_2d(19, 0, 5)

    asm.label(f"{fn_label}_q4_store")
    asm.fadd_2d(16, 16, 20)
    asm.fadd_2d(17, 17, 21)
    asm.fadd_2d(18, 18, 22)
    asm.fadd_2d(19, 19, 23)
    asm.faddp_d(0, 16)
    asm.faddp_d(1, 17)
    asm.faddp_d(2, 18)
    asm.faddp_d(3, 19)

    # Store symmetric H[a, b+k] and H[b+k, a] for k = 0..3
    asm.mul(13, 15, 24)
    asm.add(13, 13, 14)  # a*P + b
    for k in range(4):
        asm.add_imm(16, 13, k)
        asm.str_d_reg_lsl3(k, 6, 16)
        asm.add_imm(16, 14, k)
        asm.mul(17, 16, 24)
        asm.add(17, 17, 15)
        asm.str_d_reg_lsl3(k, 6, 17)

    asm.add_imm(14, 14, 4)
    asm.b(b4_hdr)

    # Remaining columns b..P-1 (1 column at a time, 2x unrolled)
    asm.label(b1_hdr)
    asm.cmp(14, 24)
    asm.b_cond("hs", a_next)
    asm.mul(7, 14, 23)
    asm.add(7, 19, 7)  # xb
    asm.mov(11, 21)  # vx_ptr
    asm.lsr_imm(12, 22, 2)
    asm.movi_v16b(16, 0)
    asm.movi_v16b(17, 0)
    q1_loop = f"{fn_label}_q1_loop"
    q1_tail = f"{fn_label}_q1_tail"
    asm.cbz(12, q1_tail)
    asm.label(q1_loop)
    asm.ldp_q_post(0, 1, 11, 32)
    asm.ldp_q_post(2, 3, 7, 32)
    asm.fmla_2d(16, 0, 2)
    asm.fmla_2d(17, 1, 3)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", q1_loop)

    asm.label(q1_tail)
    asm.tbz(22, 1, f"{fn_label}_q1_store")
    asm.ldr_q(0, 11, 0)
    asm.ldr_q(2, 7, 0)
    asm.fmla_2d(16, 0, 2)

    asm.label(f"{fn_label}_q1_store")
    asm.fadd_2d(16, 16, 17)
    asm.faddp_d(0, 16)
    asm.mul(13, 15, 24)
    asm.add(13, 13, 14)
    asm.str_d_reg_lsl3(0, 6, 13)
    asm.mul(17, 14, 24)
    asm.add(17, 17, 15)
    asm.str_d_reg_lsl3(0, 6, 17)

    asm.add_imm(14, 14, 1)
    asm.b(b1_hdr)

    asm.label(a_next)
    asm.add_imm(15, 15, 1)
    asm.b(a_loop)

    asm.label(done_lbl)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_eval_logit_ll_and_p(
    asm: Arm64Asm, exp_labels: dict[str, str], fn_label: str = "_eval_logit_ll_and_p"
) -> None:
    """Fused Logit log-likelihood & p_buf evaluation using hoisted exp_2d + _ln_2d + bsl.16b.

    Input:
      x0 = X_col, x1 = d_ptr, x2 = w_ptr, x3 = N_even, x4 = stride, x5 = P,
      x6 = beta_ptr, x7 = eta_buf, x8 = p_buf (note: passed via x0..x7 + stack or x8!)
    Convention: x8 = p_buf (caller sets x8 before bl).
    Output: x0 = 1 if ok (d0 = ll), 0 if |eta| > 300 or non-finite.
    Preserves x19-x28, FP, LR.
    """
    c_lim = asm.add_f64x2_const(f"{fn_label}_lim", 300.0)
    c_zero = asm.add_f64x2_const(f"{fn_label}_zero", 0.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    # Save args across _compute_eta call
    asm.mov(20, 1)  # d_ptr
    asm.mov(21, 2)  # w_ptr
    asm.mov(22, 3)  # N_even
    asm.mov(23, 7)  # eta_buf
    asm.mov(24, 8)  # p_buf

    # _compute_eta(X_col=x0, N_even=x3, stride=x4, P=x5, beta=x6, eta_buf=x7)
    asm.mov(1, 3)
    asm.mov(2, 4)
    asm.mov(3, 5)
    asm.mov(4, 6)
    asm.mov(5, 7)
    asm.bl("_compute_eta")

    # Hoist exp_2d constants into v12..v14, v17..v31 (preserved by _ln_2d which only clobbers v0..v6!)
    # Note: v14 = 1.0, free regs across exp_2d & _ln_2d: v7..v11, v15..v16!
    emit_exp_2d_preload_regs(asm, exp_labels)
    asm.ldr_q_lit(11, c_lim)
    asm.ldr_q_lit(10, c_zero)
    asm.movi_v16b(15, 0)  # ll accumulator (v15)
    asm.movi_v16b(16, 0)  # bad-range mask accumulator (v16)

    asm.mov(9, 23)  # eta_ptr
    asm.mov(10, 24)  # p_ptr
    asm.mov(11, 20)  # d_ptr
    asm.mov(12, 21)  # w_ptr
    asm.lsr_imm(13, 22, 1)  # pairs = N_even / 2

    loop = f"{fn_label}_loop"
    fail_lbl = f"{fn_label}_fail"
    asm.label(loop)
    asm.ldr_q_post(7, 9, 16)  # v7 = eta
    asm.fabs_2d(0, 7)  # v0 = |eta|
    asm.fcmgt_2d(1, 0, 11)  # v1 = (|eta| > 300.0)
    asm.orr_v16b(16, 16, 1)

    # e = exp(-|eta|) using hoisted exp_2d (clobbers v0..v5, preserves v6..v11, v12..v31)
    asm.fneg_2d(0, 0)
    emit_exp_2d_inline_hoisted(asm)  # v0 = e = exp(-|eta|)

    # denom = 1 + e (v8), p = (eta >= 0 ? 1 : e) / denom -> store to p_buf
    asm.fadd_2d(8, 14, 0)  # v8 = 1.0 + e (v14 == 1.0)
    asm.fcmge_2d(9, 7, 10)  # v9 = (eta >= 0.0)
    asm.bsl_16b(9, 14, 0)  # v9 = (eta >= 0 ? 1.0 : e)
    asm.fdiv_2d(9, 9, 8)  # v9 = p
    asm.str_q_post(9, 10, 16)

    # sp = max(eta, 0) + ln(1 + e) via _ln_2d (clobbers v0..v6 only; preserves v7..v31 & GP!)
    asm.orr_v16b(0, 8, 8)  # v0 = 1 + e
    asm.bl("_ln_2d")  # v0 = ln(1 + e)
    asm.fmax_2d(1, 7, 10)  # v1 = max(eta, 0.0)
    asm.fadd_2d(1, 1, 0)  # v1 = sp
    asm.fneg_2d(1, 1)  # v1 = -sp
    asm.ldr_q_post(2, 11, 16)  # v2 = d
    asm.fmla_2d(1, 2, 7)  # v1 = d * eta - sp
    asm.ldr_q_post(3, 12, 16)  # v3 = w
    asm.fmla_2d(15, 3, 1)  # v15 += w * (d * eta - sp)

    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", loop)

    # Check bad mask (both 64-bit lanes of v16 must be 0)
    asm.fmov_x_d(9, 16)
    asm.umov_x_d1(10, 16)
    asm.orr_reg(9, 9, 10)
    asm.cbnz(9, fail_lbl)

    asm.faddp_d(0, 15)  # d0 = ll
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.movz(0, 1)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_eval_gamma_dev_and_r(
    asm: Arm64Asm, exp_labels: dict[str, str], fn_label: str = "_eval_gamma_dev_and_r"
) -> None:
    """Fused zero-division Gamma-Log deviance & score residual r_buf = w_pos * (y*exp(-eta) - 1).

    Input:
      x0 = X_col, x1 = y_ptr, x2 = ln_y_ptr, x3 = w_pos_ptr, x4 = N_even,
      x5 = stride, x6 = P, x7 = beta_ptr, x8 = eta_buf, x9 = r_buf
    Output: x0 = 1 if ok (d0 = dev), 0 if |eta| > 300 or non-finite.
    Preserves x19-x28, FP, LR.
    """
    c_lim = asm.add_f64x2_const(f"{fn_label}_lim", 300.0)
    c_two = asm.add_f64_const(f"{fn_label}_two", 2.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 1)  # y_ptr
    asm.mov(21, 2)  # ln_y_ptr
    asm.mov(22, 3)  # w_pos_ptr
    asm.mov(23, 4)  # N_even
    asm.mov(24, 8)  # eta_buf
    asm.mov(25, 9)  # r_buf

    # _compute_eta(X_col=x0, N_even=x4, stride=x5, P=x6, beta=x7, eta_buf=x8)
    asm.mov(1, 4)
    asm.mov(2, 5)
    asm.mov(3, 6)
    asm.mov(4, 7)
    asm.mov(5, 8)
    asm.bl("_compute_eta")

    emit_exp_2d_preload_regs(asm, exp_labels)  # v14 = 1.0
    asm.ldr_q_lit(11, c_lim)
    asm.movi_v16b(15, 0)  # dev accumulator
    asm.movi_v16b(16, 0)  # bad mask

    asm.mov(9, 24)  # eta_ptr
    asm.mov(10, 20)  # y_ptr
    asm.mov(11, 21)  # ln_y_ptr
    asm.mov(12, 22)  # w_pos_ptr
    asm.mov(13, 25)  # r_ptr
    asm.lsr_imm(14, 23, 1)  # pairs

    loop = f"{fn_label}_loop"
    fail_lbl = f"{fn_label}_fail"
    asm.label(loop)
    asm.ldr_q_post(7, 9, 16)  # v7 = eta
    asm.fabs_2d(0, 7)
    asm.fcmgt_2d(1, 0, 11)
    asm.orr_v16b(16, 16, 1)

    asm.fneg_2d(0, 7)  # v0 = -eta
    emit_exp_2d_inline_hoisted(asm)  # v0 = inv_mu = exp(-eta)

    asm.ldr_q_post(8, 10, 16)  # v8 = y
    asm.ldr_q_post(9, 11, 16)  # v9 = ln_y
    asm.ldr_q_post(10, 12, 16)  # v10 = w_pos

    asm.fmul_2d(1, 8, 0)  # v1 = y * inv_mu
    asm.fsub_2d(1, 1, 14)  # v1 = y * inv_mu - 1.0 (v14 == 1.0)
    asm.fmul_2d(2, 10, 1)  # v2 = w_pos * (y * inv_mu - 1.0)
    asm.str_q_post(2, 13, 16)  # r_buf = v2

    asm.fsub_2d(3, 9, 7)  # v3 = ln_y - eta
    asm.fsub_2d(1, 1, 3)  # v1 = (y/mu - 1) - (ln_y - eta)
    asm.fmla_2d(15, 10, 1)  # acc += w_pos * term

    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", loop)

    asm.fmov_x_d(9, 16)
    asm.umov_x_d1(10, 16)
    asm.orr_reg(9, 9, 10)
    asm.cbnz(9, fail_lbl)

    asm.faddp_d(0, 15)
    asm.ldr_d_lit(1, c_two)
    asm.fmul_d(0, 0, 1)  # dev = 2 * acc
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.movz(0, 1)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_fit_logit_irls(asm: Arm64Asm, fn_label: str = "_fit_logit_irls") -> None:
    """Damped Newton-Raphson IRLS for Survey-Weighted Logistic Regression.

    Input (struct pointer in x0 holding 10 uint64 fields):
      [0]=X_col, [8]=d_ptr, [16]=w_ptr, [24]=N_even, [32]=stride, [40]=P,
      [48]=beta_ptr, [56]=eta_buf, [64]=v_buf, [72]=r_buf, [80]=vx_tmp, [88]=scratch_mat
    Output: x0 = 1 if converged (d0 = ll1, x1 = iters), 0 if failed/separated.
    Preserves x19-x28, FP, LR.
    Scratch layout at scratch_mat:
      +0:     H (1024*8 = 8192 B)
      +8192:  L (8192 B)
      +16384: g (256 B)
      +16640: step (256 B)
      +16896: cand (256 B)
    """
    c_one2 = asm.add_f64x2_const(f"{fn_label}_one2", 1.0)
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    c_half = asm.add_f64_const(f"{fn_label}_half", 0.5)
    c_min_alpha = asm.add_f64_const(f"{fn_label}_min_a", 1.0 / 65536.0)
    c_tol_ll = asm.add_f64_const(f"{fn_label}_tol_ll", 1e-11)
    c_tol_step = asm.add_f64_const(f"{fn_label}_tol_st", 1e-12)
    c_max_beta = asm.add_f64_const(f"{fn_label}_max_b", 40.0)
    c_zero = asm.add_f64_const(f"{fn_label}_zero", 0.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.sub_imm(SP, SP, 32)  # [SP+0]=cur_ll, [SP+8]=alpha, [SP+16]=next_ll, [SP+24]=it

    asm.mov(20, 0)  # x20 = args struct ptr
    asm.ldr(21, 20, 40)  # x21 = P
    asm.ldr(22, 20, 88)  # x22 = scratch_mat
    asm.ldr(23, 20, 48)  # x23 = beta_ptr

    # Initial eval_logit_ll_and_p (stores p into v_buf)
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 8)
    asm.ldr(2, 20, 16)
    asm.ldr(3, 20, 24)
    asm.ldr(4, 20, 32)
    asm.mov(5, 21)
    asm.mov(6, 23)
    asm.ldr(7, 20, 56)
    asm.ldr(8, 20, 64)
    asm.bl("_eval_logit_ll_and_p")
    fail_lbl = f"{fn_label}_fail"
    asm.cbz(0, fail_lbl)
    asm.str_d(0, SP, 0)  # cur_ll

    asm.movz(24, 1)  # it = 1
    it_loop = f"{fn_label}_it_loop"
    asm.label(it_loop)
    asm.cmp_imm(24, 40)
    asm.b_cond("hi", fail_lbl)

    # Compute r_buf = w*(d - p) and v_buf = w*p*(1 - p) in-place from p in v_buf (NEON .2d)
    asm.ldr(9, 20, 64)  # v_buf (currently p)
    asm.ldr(10, 20, 16)  # w_ptr
    asm.ldr(11, 20, 8)  # d_ptr
    asm.ldr(12, 20, 72)  # r_buf
    asm.ldr(13, 20, 24)  # N_even
    asm.lsr_imm(13, 13, 1)
    asm.ldr_q_lit(4, c_one2)
    rv_loop = f"{fn_label}_rv_loop"
    asm.label(rv_loop)
    asm.ldr_q(0, 9, 0)  # p
    asm.ldr_q_post(1, 10, 16)  # w
    asm.ldr_q_post(2, 11, 16)  # d
    asm.fsub_2d(3, 2, 0)  # d - p
    asm.fmul_2d(3, 1, 3)  # w*(d - p)
    asm.str_q_post(3, 12, 16)
    asm.fsub_2d(3, 4, 0)  # 1 - p
    asm.fmul_2d(0, 0, 3)  # p*(1 - p)
    asm.fmul_2d(0, 1, 0)  # w*p*(1 - p)
    asm.str_q_post(0, 9, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", rv_loop)

    # g = X^T * r_buf -> scratch_mat + 16384
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 72)
    asm.ldr(2, 20, 24)
    asm.ldr(3, 20, 32)
    asm.mov(4, 21)
    asm.mov_imm64(5, 16384)
    asm.add(5, 22, 5)
    asm.bl("_compute_grad")

    # H = X^T diag(v_buf) X -> scratch_mat + 0
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 64)
    asm.ldr(2, 20, 80)
    asm.ldr(3, 20, 24)
    asm.ldr(4, 20, 32)
    asm.mov(5, 21)
    asm.mov(6, 22)
    asm.bl("_build_weighted_xtx")

    # Cholesky factor H -> L (scratch_mat + 8192)
    asm.mov(0, 22)
    asm.mov_imm64(1, 8192)
    asm.add(1, 22, 1)
    asm.mov(2, 21)
    asm.bl("_cholesky_factor")
    asm.cbz(0, fail_lbl)

    # Cholesky solve L * step = g -> scratch_mat + 16640
    asm.mov_imm64(0, 8192)
    asm.add(0, 22, 0)
    asm.mov_imm64(1, 16384)
    asm.add(1, 22, 1)
    asm.mov_imm64(2, 16640)
    asm.add(2, 22, 2)
    asm.mov(3, 21)
    asm.bl("_cholesky_solve")

    # Backtracking line search: alpha = 1.0 down to 1/65536
    asm.ldr_d_lit(0, c_one)
    asm.str_d(0, SP, 8)  # alpha

    bt_loop = f"{fn_label}_bt_loop"
    bt_halve = f"{fn_label}_bt_halve"
    bt_acc = f"{fn_label}_bt_acc"
    asm.label(bt_loop)
    asm.ldr_d(0, SP, 8)  # alpha
    asm.ldr_d_lit(1, c_min_alpha)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", f"{fn_label}_bt_try")
    asm.b(fail_lbl)

    asm.label(f"{fn_label}_bt_try")
    # cand[p] = beta[p] + alpha * step[p]
    asm.mov_imm64(9, 16640)
    asm.add(9, 22, 9)  # step
    asm.mov_imm64(10, 16896)
    asm.add(10, 22, 10)  # cand
    asm.movz(11, 0)
    cand_loop = f"{fn_label}_cand_loop"
    asm.label(cand_loop)
    asm.ldr_d_reg_lsl3(1, 23, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 21)
    asm.b_cond("lo", cand_loop)

    # eval_logit_ll_and_p(cand) -> d0 = next_ll, updates v_buf = p
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 8)
    asm.ldr(2, 20, 16)
    asm.ldr(3, 20, 24)
    asm.ldr(4, 20, 32)
    asm.mov(5, 21)
    asm.mov_imm64(6, 16896)
    asm.add(6, 22, 6)
    asm.ldr(7, 20, 56)
    asm.ldr(8, 20, 64)
    asm.bl("_eval_logit_ll_and_p")
    asm.cbz(0, bt_halve)
    asm.str_d(0, SP, 16)  # next_ll

    # Accept if next_ll >= cur_ll - 1e-11 * (1 + |cur_ll|)
    asm.ldr_d(1, SP, 0)  # cur_ll
    asm.fabs_d(2, 1)
    asm.ldr_d_lit(3, c_one)
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, c_tol_ll)
    asm.fmsub_d(1, 2, 3, 1)  # d1 = cur_ll - tol*(1+|cur_ll|)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", bt_acc)

    asm.label(bt_halve)
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, c_half)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 8)
    asm.b(bt_loop)

    # Accepted: beta = cand, cur_ll = next_ll, check max_beta <= 40 & max_step < 1e-12
    asm.label(bt_acc)
    asm.ldr_d(0, SP, 16)
    asm.str_d(0, SP, 0)  # cur_ll = next_ll
    asm.ldr_d(4, SP, 8)  # alpha
    asm.ldr_d_lit(5, c_zero)  # max_step
    asm.ldr_d_lit(6, c_zero)  # max_beta
    asm.mov_imm64(9, 16640)
    asm.add(9, 22, 9)  # step
    asm.mov_imm64(10, 16896)
    asm.add(10, 22, 10)  # cand
    asm.movz(11, 0)
    upd_loop = f"{fn_label}_upd_loop"
    asm.label(upd_loop)
    asm.ldr_d_reg_lsl3(1, 10, 11)  # cand[p]
    asm.str_d_reg_lsl3(1, 23, 11)  # beta[p] = cand[p]
    asm.fabs_d(1, 1)
    asm.fmax_d(6, 6, 1)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmul_d(2, 2, 4)
    asm.fabs_d(2, 2)
    asm.fmax_d(5, 5, 2)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 21)
    asm.b_cond("lo", upd_loop)

    asm.ldr_d_lit(1, c_max_beta)
    asm.fcmp_d(6, 1)
    asm.b_cond("gt", fail_lbl)

    asm.ldr_d_lit(1, c_tol_step)
    asm.fcmp_d(5, 1)
    asm.b_cond("mi", f"{fn_label}_conv")

    asm.add_imm(24, 24, 1)
    asm.b(it_loop)

    asm.label(f"{fn_label}_conv")
    asm.ldr_d(0, SP, 0)  # ll1
    asm.mov(1, 24)  # iters
    asm.movz(0, 1)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_fit_gamma_log_irls(asm: Arm64Asm, fn_label: str = "_fit_gamma_log_irls") -> None:
    """Survey-Weighted Gamma-Log IRLS (constant Fisher matrix H_2 factored ONCE!).

    Input (struct pointer in x0 holding 13 uint64 fields):
      [0]=X_col, [8]=y_ptr, [16]=ln_y_ptr, [24]=w_pos_ptr, [32]=N_even, [40]=stride,
      [48]=P, [56]=beta_ptr, [64]=eta_buf, [72]=r_buf, [80]=vx_tmp, [88]=scratch_mat,
      [96]=L_out_ptr (0 = do not copy L)
    Output: x0 = 1 if converged (d0 = dev2, x1 = iters), 0 if failed.
    Preserves x19-x28, FP, LR.
    """
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    c_half = asm.add_f64_const(f"{fn_label}_half", 0.5)
    c_min_alpha = asm.add_f64_const(f"{fn_label}_min_a", 1.0 / 65536.0)
    c_tol_d = asm.add_f64_const(f"{fn_label}_tol_d", 1e-11)
    c_tol_step = asm.add_f64_const(f"{fn_label}_tol_st", 1e-12)
    c_max_beta = asm.add_f64_const(f"{fn_label}_max_b", 40.0)
    c_zero = asm.add_f64_const(f"{fn_label}_zero", 0.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.sub_imm(SP, SP, 32)  # [SP+0]=cur_dev, [SP+8]=alpha, [SP+16]=next_dev

    asm.mov(20, 0)
    asm.ldr(21, 20, 48)  # P
    asm.ldr(22, 20, 88)  # scratch_mat
    asm.ldr(23, 20, 56)  # beta_ptr
    fail_lbl = f"{fn_label}_fail"

    # Build H = X^T diag(w_pos) X ONCE and Cholesky factor -> L (scratch_mat + 8192)
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 24)
    asm.ldr(2, 20, 80)
    asm.ldr(3, 20, 32)
    asm.ldr(4, 20, 40)
    asm.mov(5, 21)
    asm.mov(6, 22)
    asm.bl("_build_weighted_xtx")

    asm.mov(0, 22)
    asm.mov_imm64(1, 8192)
    asm.add(1, 22, 1)
    asm.mov(2, 21)
    asm.bl("_cholesky_factor")
    asm.cbz(0, fail_lbl)

    # Optionally copy L to L_out_ptr (used by Pregibon Link Test for exact SE)
    asm.ldr(9, 20, 96)
    no_copy_l = f"{fn_label}_nocopyl"
    asm.cbz(9, no_copy_l)
    asm.mov_imm64(10, 8192)
    asm.add(10, 22, 10)
    asm.mul(11, 21, 21)
    cp_l = f"{fn_label}_cpl"
    asm.label(cp_l)
    asm.ldr_d_post(0, 10, 8)
    asm.str_d_post(0, 9, 8)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", cp_l)
    asm.label(no_copy_l)

    # Initial eval_gamma_dev_and_r
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 8)
    asm.ldr(2, 20, 16)
    asm.ldr(3, 20, 24)
    asm.ldr(4, 20, 32)
    asm.ldr(5, 20, 40)
    asm.mov(6, 21)
    asm.mov(7, 23)
    asm.ldr(8, 20, 64)
    asm.ldr(9, 20, 72)
    asm.bl("_eval_gamma_dev_and_r")
    asm.cbz(0, fail_lbl)
    asm.str_d(0, SP, 0)  # cur_dev

    asm.movz(24, 1)  # it = 1
    it_loop = f"{fn_label}_it_loop"
    asm.label(it_loop)
    asm.cmp_imm(24, 150)
    asm.b_cond("hi", fail_lbl)

    # g = X^T * r_buf -> scratch_mat + 16384
    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 72)
    asm.ldr(2, 20, 32)
    asm.ldr(3, 20, 40)
    asm.mov(4, 21)
    asm.mov_imm64(5, 16384)
    asm.add(5, 22, 5)
    asm.bl("_compute_grad")

    # Solve L step = g -> scratch_mat + 16640
    asm.mov_imm64(0, 8192)
    asm.add(0, 22, 0)
    asm.mov_imm64(1, 16384)
    asm.add(1, 22, 1)
    asm.mov_imm64(2, 16640)
    asm.add(2, 22, 2)
    asm.mov(3, 21)
    asm.bl("_cholesky_solve")

    asm.ldr_d_lit(0, c_one)
    asm.str_d(0, SP, 8)  # alpha

    bt_loop = f"{fn_label}_bt_loop"
    bt_halve = f"{fn_label}_bt_halve"
    bt_acc = f"{fn_label}_bt_acc"
    asm.label(bt_loop)
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, c_min_alpha)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", f"{fn_label}_bt_try")
    asm.b(fail_lbl)

    asm.label(f"{fn_label}_bt_try")
    asm.mov_imm64(9, 16640)
    asm.add(9, 22, 9)
    asm.mov_imm64(10, 16896)
    asm.add(10, 22, 10)
    asm.movz(11, 0)
    cand_loop = f"{fn_label}_cand_loop"
    asm.label(cand_loop)
    asm.ldr_d_reg_lsl3(1, 23, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 21)
    asm.b_cond("lo", cand_loop)

    asm.ldr(0, 20, 0)
    asm.ldr(1, 20, 8)
    asm.ldr(2, 20, 16)
    asm.ldr(3, 20, 24)
    asm.ldr(4, 20, 32)
    asm.ldr(5, 20, 40)
    asm.mov(6, 21)
    asm.mov_imm64(7, 16896)
    asm.add(7, 22, 7)
    asm.ldr(8, 20, 64)
    asm.ldr(9, 20, 72)
    asm.bl("_eval_gamma_dev_and_r")
    asm.cbz(0, bt_halve)
    asm.str_d(0, SP, 16)  # next_dev

    # Accept if next_dev <= cur_dev + 1e-11 * (1 + |cur_dev|)
    asm.ldr_d(1, SP, 0)
    asm.fabs_d(2, 1)
    asm.ldr_d_lit(3, c_one)
    asm.fadd_d(2, 2, 3)
    asm.ldr_d_lit(3, c_tol_d)
    asm.fmadd_d(1, 2, 3, 1)  # d1 = cur_dev + tol*(1+|cur_dev|)
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", bt_acc)  # ordered <= (never branches on NaN!)

    asm.label(bt_halve)
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, c_half)
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 8)
    asm.b(bt_loop)

    asm.label(bt_acc)
    asm.ldr_d(0, SP, 16)
    asm.str_d(0, SP, 0)
    asm.ldr_d(4, SP, 8)  # alpha
    asm.ldr_d_lit(5, c_zero)  # max_step
    asm.ldr_d_lit(6, c_zero)  # max_beta
    asm.mov_imm64(9, 16640)
    asm.add(9, 22, 9)
    asm.mov_imm64(10, 16896)
    asm.add(10, 22, 10)
    asm.movz(11, 0)
    upd_loop = f"{fn_label}_upd_loop"
    asm.label(upd_loop)
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.str_d_reg_lsl3(1, 23, 11)
    asm.fabs_d(1, 1)
    asm.fmax_d(6, 6, 1)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmul_d(2, 2, 4)
    asm.fabs_d(2, 2)
    asm.fmax_d(5, 5, 2)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 21)
    asm.b_cond("lo", upd_loop)

    asm.ldr_d_lit(1, c_max_beta)
    asm.fcmp_d(6, 1)
    asm.b_cond("gt", fail_lbl)

    asm.ldr_d_lit(1, c_tol_step)
    asm.fcmp_d(5, 1)
    asm.b_cond("mi", f"{fn_label}_conv")

    asm.add_imm(24, 24, 1)
    asm.b(it_loop)

    asm.label(f"{fn_label}_conv")
    asm.ldr_d(0, SP, 0)
    asm.mov(1, 24)
    asm.movz(0, 1)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_park(asm: Arm64Asm, fn_label: str = "_compute_park") -> None:
    """Vectorized NEON .2d Manning-Mullahy (2001) Modified Park Test: WLS ln((y-mu)^2) on [1, eta2].

    Input:
      x0 = w_pos_ptr, x1 = y_ptr, x2 = mu2_ptr, x3 = eta2_ptr, x4 = zy_buf,
      x5 = N_even, x6 = need_se (0 = lambda only for bootstrap, 1 = alpha + lambda + se)
    Output:
      x0 = 1 if valid (d0 = park_alpha, d1 = park_lambda, d2 = park_se), 0 if degenerate/non-finite.
    Preserves x19-x28, FP, LR.
    """
    c_zero2 = asm.add_f64x2_const(f"{fn_label}_zero2", 0.0)
    c_one2 = asm.add_f64x2_const(f"{fn_label}_one2", 1.0)
    c_zero = asm.add_f64_const(f"{fn_label}_zero", 0.0)
    c_two = asm.add_f64_const(f"{fn_label}_two", 2.0)
    c_three = asm.add_f64_const(f"{fn_label}_three", 3.0)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)

    fail_lbl = f"{fn_label}_fail"
    asm.ldr_q_lit(14, c_zero2)
    asm.ldr_q_lit(15, c_one2)
    for vr in range(16, 22):
        asm.movi_v16b(vr, 0)  # v16=sw, v17=sx, v18=sy, v19=sxx, v20=sxy, v21=n_ok

    asm.mov(9, 0)  # w_pos
    asm.mov(10, 1)  # y
    asm.mov(11, 2)  # mu2
    asm.mov(12, 3)  # eta2
    asm.mov(13, 4)  # zy_buf
    asm.lsr_imm(14, 5, 1)  # pairs = N_even / 2

    p1_loop = f"{fn_label}_p1"
    asm.label(p1_loop)
    asm.ldr_q_post(7, 9, 16)  # wp
    asm.ldr_q_post(8, 10, 16)  # y
    asm.ldr_q_post(9, 11, 16)  # mu2
    asm.ldr_q_post(10, 12, 16)  # zx = eta2

    asm.fsub_2d(11, 8, 9)  # diff = y - mu2
    asm.fmul_2d(11, 11, 11)  # r2 = diff^2
    asm.fcmgt_2d(12, 7, 14)  # wp > 0
    asm.fcmgt_2d(13, 11, 14)  # r2 > 0
    asm.and_v16b(12, 12, 13)  # v12 = ok mask

    asm.orr_v16b(0, 12, 12)
    asm.bsl_16b(0, 11, 15)  # v0 = ok ? r2 : 1.0
    asm.bl("_ln_2d")  # v0 = zy (preserves v7..v31 & GP!)
    asm.str_q_post(0, 13, 16)  # save zy into zy_buf

    asm.orr_v16b(1, 12, 12)
    asm.bsl_16b(1, 7, 14)  # v1 = zw = ok ? wp : 0.0
    asm.bsl_16b(12, 15, 14)  # v12 = ok ? 1.0 : 0.0

    asm.fadd_2d(16, 16, 1)  # sw
    asm.fadd_2d(21, 21, 12)  # n_ok
    asm.fmla_2d(17, 1, 10)  # sx += zw * zx
    asm.fmla_2d(18, 1, 0)  # sy += zw * zy
    asm.fmul_2d(2, 1, 10)  # zw * zx
    asm.fmla_2d(19, 2, 10)  # sxx += zw * zx^2
    asm.fmla_2d(20, 2, 0)  # sxy += zw * zx * zy

    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", p1_loop)

    # Horizontal reductions
    asm.faddp_d(16, 16)  # sw
    asm.faddp_d(17, 17)  # sx
    asm.faddp_d(18, 18)  # sy
    asm.faddp_d(19, 19)  # sxx
    asm.faddp_d(20, 20)  # sxy
    asm.faddp_d(21, 21)  # n_ok

    asm.ldr_d_lit(7, c_zero)
    asm.fcmp_d(16, 7)
    asm.b_cond("gt", f"{fn_label}_sw_ok")
    asm.b(fail_lbl)
    asm.label(f"{fn_label}_sw_ok")

    asm.fdiv_d(1, 17, 16)  # xbar = sx / sw
    asm.fdiv_d(2, 18, 16)  # ybar = sy / sw
    asm.fmul_d(3, 16, 1)  # sw * xbar
    asm.fmsub_d(22, 3, 1, 19)  # sxx_c = sxx - sw*xbar^2
    asm.fmsub_d(5, 3, 2, 20)  # sxy_c = sxy - sw*xbar*ybar

    asm.fmov_d(0, 22)
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.fcmp_d(22, 7)
    asm.b_cond("gt", f"{fn_label}_sxx_ok")
    asm.b(fail_lbl)
    asm.label(f"{fn_label}_sxx_ok")

    asm.fdiv_d(23, 5, 22)  # d23 = park_lambda
    asm.fmsub_d(24, 23, 1, 2)  # d24 = park_alpha = ybar - lambda * xbar

    asm.fmov_d(0, 23)
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.fmov_d(0, 24)
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)

    # If need_se == 0, return immediately with (alpha, lambda, 0.0)
    asm.cbnz(6, f"{fn_label}_do_se")
    asm.fmov_d(0, 24)
    asm.fmov_d(1, 23)
    asm.fmov_d(2, 7)
    asm.movz(0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # Pass 2: vectorized NEON RSS & park_se
    asm.label(f"{fn_label}_do_se")
    asm.ldr_d_lit(8, c_three)
    asm.fcmp_d(21, 8)
    asm.b_cond("ge", f"{fn_label}_nok_ok")
    asm.b(fail_lbl)
    asm.label(f"{fn_label}_nok_ok")

    asm.dup_2d_elem0(25, 24)  # alpha_v
    asm.dup_2d_elem0(26, 23)  # lambda_v
    asm.movi_v16b(27, 0)  # rss_v

    asm.mov(9, 0)  # w_pos
    asm.mov(10, 1)  # y
    asm.mov(11, 2)  # mu2
    asm.mov(12, 3)  # eta2
    asm.mov(13, 4)  # zy_buf
    asm.lsr_imm(15, 5, 1)  # pairs

    p2_loop = f"{fn_label}_p2"
    asm.label(p2_loop)
    asm.ldr_q_post(7, 9, 16)  # wp
    asm.ldr_q_post(8, 10, 16)  # y
    asm.ldr_q_post(9, 11, 16)  # mu2
    asm.ldr_q_post(10, 12, 16)  # zx
    asm.ldr_q_post(0, 13, 16)  # zy

    asm.fsub_2d(11, 8, 9)
    asm.fmul_2d(11, 11, 11)  # r2
    asm.fcmgt_2d(12, 7, 14)  # wp > 0
    asm.fcmgt_2d(13, 11, 14)  # r2 > 0
    asm.and_v16b(12, 12, 13)  # ok
    asm.bsl_16b(12, 7, 14)  # zw = ok ? wp : 0.0

    asm.orr_v16b(4, 25, 25)  # alpha_v
    asm.fmla_2d(4, 26, 10)  # alpha + lambda * zx
    asm.fsub_2d(4, 0, 4)  # e = zy - (alpha + lambda * zx)
    asm.fmul_2d(4, 4, 4)  # e^2
    asm.fmla_2d(27, 12, 4)  # rss_v += zw * e^2

    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", p2_loop)

    asm.faddp_d(0, 27)  # rss
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)
    asm.ldr_d_lit(7, c_zero)
    asm.fcmp_d(0, 7)
    asm.b_cond("ge", f"{fn_label}_rss_ok")
    asm.b(fail_lbl)
    asm.label(f"{fn_label}_rss_ok")

    asm.ldr_d_lit(8, c_two)
    asm.fsub_d(1, 21, 8)  # n_ok - 2
    asm.fdiv_d(0, 0, 1)
    asm.fdiv_d(0, 0, 22)  # / sxx_c
    asm.fsqrt_d(0, 0)  # d0 = park_se
    _emit_is_finite_d0(asm, fail_lbl, 9, 10)

    asm.fmov_d(2, 0)  # d2 = park_se
    asm.fmov_d(0, 24)  # d0 = park_alpha
    asm.fmov_d(1, 23)  # d1 = park_lambda
    asm.movz(0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(fail_lbl)
    asm.movz(0, 0)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_ames(
    asm: Arm64Asm, exp_labels: dict[str, str], fn_label: str = "_compute_ames"
) -> None:
    """NEON .2d Combined Unconditional AMEs (continuous + standalone binary + categorical groups).

    For mutually exclusive categorical groups (`cat_group[k] = g > 0`), evaluates each target
    level `k` against the true reference category (setting target = 1 and ALL siblings in group
    `g` = 0, contrasted against ALL indicators in group `g` = 0), sharing `(q_ref, mu_ref, ey_ref)`
    across all members of group `g`.

    Input (struct pointer in x0 holding 16 uint64 fields):
      [0]=X_col, [8]=w_ptr, [16]=N_even, [24]=stride, [32]=P, [40]=bin_mask,
      [48]=beta1_ptr, [56]=beta2_ptr, [64]=eta1_buf, [72]=eta2_buf,
      [80]=q_buf, [88]=mu_buf, [96]=ey_buf, [104]=ame_out,
      [112]=cat_group_ptr (32 bytes), [120]=ref_buf_3n (3 * stride * 8 bytes)
    Preserves x19-x28, FP, LR.
    """
    c_one2 = asm.add_f64x2_const(f"{fn_label}_one2", 1.0)
    c_half2 = asm.add_f64x2_const(f"{fn_label}_half2", 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.sub_imm(SP, SP, 16)  # [SP+0] = w_tot, [SP+8] = saved x28
    asm.str(28, SP, 8)

    asm.mov(20, 0)  # args struct
    asm.ldr(21, 20, 16)  # N_even
    asm.ldr(22, 20, 24)  # stride
    asm.lsl_imm(22, 22, 3)  # col_bytes = stride * 8
    asm.ldr(23, 20, 32)  # P
    asm.ldr(24, 20, 40)  # bin_mask (unshifted)
    asm.movz(26, 0)  # done_groups bitmask

    # Pass 0: precompute q = exp(-eta1), mu = exp(eta2), ey = mu / (1 + q), w_tot, sum_ey
    emit_exp_2d_preload_regs(asm, exp_labels)  # v14 = 1.0
    asm.movi_v16b(15, 0)  # w_tot_v
    asm.movi_v16b(16, 0)  # ey_v

    asm.ldr(9, 20, 8)  # w_ptr
    asm.ldr(10, 20, 64)  # eta1_ptr
    asm.ldr(11, 20, 72)  # eta2_ptr
    asm.ldr(12, 20, 80)  # q_ptr
    asm.ldr(13, 20, 88)  # mu_ptr
    asm.ldr(14, 20, 96)  # ey_ptr
    asm.lsr_imm(15, 21, 1)  # pairs

    p0_loop = f"{fn_label}_p0_loop"
    asm.label(p0_loop)
    asm.ldr_q_post(0, 10, 16)
    asm.fneg_2d(0, 0)
    emit_exp_2d_inline_hoisted(asm)  # v0 = q = exp(-eta1)
    asm.orr_v16b(7, 0, 0)  # v7 = q
    asm.str_q_post(7, 12, 16)

    asm.ldr_q_post(0, 11, 16)
    emit_exp_2d_inline_hoisted(asm)  # v0 = mu = exp(eta2)
    asm.str_q_post(0, 13, 16)

    asm.fadd_2d(1, 14, 7)  # 1 + q
    asm.fdiv_2d(1, 0, 1)  # ey = mu / (1 + q)
    asm.str_q_post(1, 14, 16)

    asm.ldr_q_post(2, 9, 16)  # w
    asm.fadd_2d(15, 15, 2)
    asm.fmla_2d(16, 2, 1)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", p0_loop)

    asm.faddp_d(0, 15)  # w_tot
    asm.str_d(0, SP, 0)
    asm.faddp_d(1, 16)  # sum_ey
    asm.fdiv_d(1, 1, 0)
    asm.ldr(9, 20, 104)  # ame_out
    asm.str_d(1, 9, 0)  # ame_out[0] = pred_mean_y

    # Loop k = 1..P-1
    asm.movz(25, 1)
    k_loop = f"{fn_label}_k_loop"
    k_bin = f"{fn_label}_k_bin"
    k_cat = f"{fn_label}_k_cat"
    k_cont = f"{fn_label}_k_cont"
    k_store = f"{fn_label}_k_store"
    k_next = f"{fn_label}_k_next"
    done_lbl = f"{fn_label}_done"

    asm.label(k_loop)
    asm.cmp(25, 23)
    asm.b_cond("hs", done_lbl)

    # Check bit k of bin_mask: (bin_mask >> k) & 1
    asm.lsrv(9, 24, 25)
    asm.tbz(9, 0, k_cont)

    # Binary covariate: check cat_group[k]
    asm.ldr(9, 20, 112)  # cat_group_ptr
    asm.ldrb_reg(27, 9, 25)  # g = cat_group[k]
    asm.cbnz(27, k_cat)
    asm.b(k_bin)

    # Continuous covariate AME: me = ey * (b2 + (q / (1 + q)) * b1)
    asm.label(k_cont)
    asm.ldr(9, 20, 48)  # beta1
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.dup_2d_elem0(16, 0)  # v16 = b1k
    asm.ldr(9, 20, 56)  # beta2
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.dup_2d_elem0(17, 0)  # v17 = b2k
    asm.ldr_q_lit(18, c_one2)
    asm.movi_v16b(19, 0)  # acc

    asm.ldr(9, 20, 8)  # w_ptr
    asm.ldr(10, 20, 80)  # q_ptr
    asm.ldr(11, 20, 96)  # ey_ptr
    asm.lsr_imm(12, 21, 1)
    cont_loop = f"{fn_label}_cont_loop"
    asm.label(cont_loop)
    asm.ldr_q_post(0, 9, 16)  # w
    asm.ldr_q_post(1, 10, 16)  # q
    asm.ldr_q_post(2, 11, 16)  # ey
    asm.fadd_2d(3, 18, 1)  # 1 + q
    asm.fdiv_2d(3, 1, 3)  # 1 - p = q / (1 + q)
    asm.orr_v16b(4, 17, 17)  # b2k
    asm.fmla_2d(4, 3, 16)  # b2k + (1 - p) * b1k
    asm.fmul_2d(4, 2, 4)  # ey * (...)
    asm.fmla_2d(19, 0, 4)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", cont_loop)
    asm.b(k_store)

    # Standalone binary 0->1 finite-difference AME (1 fdiv.2d per pair!)
    asm.label(k_bin)
    asm.ldr(9, 20, 48)  # beta1
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(16, 0, 0)  # v16 = exp(+b1k)

    asm.ldr(9, 20, 48)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(17, 0, 0)  # v17 = exp(-b1k)

    asm.ldr(9, 20, 56)  # beta2
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(18, 0, 0)  # v18 = exp(+b2k)

    asm.ldr(9, 20, 56)
    asm.ldr_d_reg_lsl3(0, 9, 25)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(20, 0, 0)  # v20 = exp(-b2k)

    asm.ldr_q_lit(21, c_one2)
    asm.ldr_q_lit(22, c_half2)
    asm.movi_v16b(19, 0)  # acc

    asm.ldr(9, 20, 0)  # X_col
    asm.mul(10, 25, 22)
    asm.add(9, 9, 10)  # xk_ptr
    asm.ldr(10, 20, 8)  # w_ptr
    asm.ldr(11, 20, 80)  # q_ptr
    asm.ldr(12, 20, 88)  # mu_ptr
    asm.ldr(13, 20, 96)  # ey_ptr
    asm.lsr_imm(14, 21, 1)

    bin_loop = f"{fn_label}_bin_loop"
    asm.label(bin_loop)
    asm.ldr_q_post(0, 9, 16)  # xk
    asm.ldr_q_post(1, 10, 16)  # w
    asm.ldr_q_post(2, 11, 16)  # q
    asm.ldr_q_post(3, 12, 16)  # mu
    asm.ldr_q_post(4, 13, 16)  # ey

    asm.fcmgt_2d(5, 0, 22)  # v5 = is1 (xk > 0.5)
    asm.orr_v16b(6, 5, 5)
    asm.bsl_16b(6, 16, 17)  # is1 ? eb1_pos : eb1_neg
    asm.fmul_2d(6, 2, 6)  # q_alt

    asm.orr_v16b(7, 5, 5)
    asm.bsl_16b(7, 20, 18)  # is1 ? eb2_neg : eb2_pos
    asm.fmul_2d(7, 3, 7)  # m_alt

    asm.fadd_2d(6, 21, 6)  # 1 + q_alt
    asm.fdiv_2d(7, 7, 6)  # ey_alt = m_alt / (1 + q_alt)

    asm.fsub_2d(6, 4, 7)  # ey - ey_alt (if is1)
    asm.fsub_2d(7, 7, 4)  # ey_alt - ey (if !is1)
    asm.bsl_16b(5, 6, 7)  # diff = is1 ? (ey - ey_alt) : (ey_alt - ey)
    asm.fmla_2d(19, 1, 5)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", bin_loop)

    asm.label(k_store)
    asm.faddp_d(0, 19)
    asm.ldr_d(1, SP, 0)  # w_tot
    asm.fdiv_d(0, 0, 1)
    asm.ldr(9, 20, 104)
    asm.str_d_reg_lsl3(0, 9, 25)
    asm.b(k_next)

    # Mutually exclusive categorical group g (x27): compute ALL members j >= k in group g!
    asm.label(k_cat)
    asm.lsrv(9, 26, 27)
    asm.tbnz(9, 0, k_next)  # group g already computed
    asm.movz(9, 1)
    asm.lslv(9, 9, 27)
    asm.orr_reg(26, 26, 9)  # mark group g done

    # Step A: copy q_buf -> q_ref (ref_buf_3n) and mu_buf -> mu_ref (ref_buf_3n + col_bytes)
    asm.ldr(9, 20, 80)  # q_buf
    asm.ldr(10, 20, 88)  # mu_buf
    asm.ldr(11, 20, 120)  # q_ref
    asm.add(12, 11, 22)  # mu_ref
    asm.lsr_imm(13, 21, 1)
    cat_cp = f"{fn_label}_cat_cp"
    asm.label(cat_cp)
    asm.ldr_q_post(0, 9, 16)
    asm.str_q_post(0, 11, 16)
    asm.ldr_q_post(1, 10, 16)
    asm.str_q_post(1, 12, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", cat_cp)

    # Step B: for each j in k..P-1 with cat_group[j] == g, clear dummy j from (q_ref, mu_ref)
    asm.mov(28, 25)  # j = k
    cat_b_loop = f"{fn_label}_cat_b"
    cat_b_next = f"{fn_label}_cat_bn"
    cat_c_start = f"{fn_label}_cat_c"
    asm.label(cat_b_loop)
    asm.cmp(28, 23)
    asm.b_cond("hs", cat_c_start)
    asm.ldr(9, 20, 112)
    asm.ldrb_reg(9, 9, 28)
    asm.cmp(9, 27)
    asm.b_cond("ne", cat_b_next)

    asm.ldr(9, 20, 48)  # beta1
    asm.ldr_d_reg_lsl3(0, 9, 28)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(16, 0, 0)  # v16 = exp(+b1j)

    asm.ldr(9, 20, 56)  # beta2
    asm.ldr_d_reg_lsl3(0, 9, 28)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(17, 0, 0)  # v17 = exp(-b2j)

    asm.ldr_q_lit(18, c_half2)
    asm.ldr(9, 20, 0)  # X_col
    asm.mul(10, 28, 22)
    asm.add(9, 9, 10)  # xj_ptr
    asm.ldr(10, 20, 120)  # q_ref
    asm.add(11, 10, 22)  # mu_ref
    asm.lsr_imm(12, 21, 1)
    cat_bi = f"{fn_label}_cat_bi"
    asm.label(cat_bi)
    asm.ldr_q_post(0, 9, 16)  # xj
    asm.ldr_q(1, 10, 0)  # qr
    asm.ldr_q(2, 11, 0)  # mr
    asm.fcmgt_2d(3, 0, 18)  # is1
    asm.fmul_2d(4, 1, 16)  # qr * exp(+b1j)
    asm.orr_v16b(5, 3, 3)
    asm.bsl_16b(5, 4, 1)
    asm.str_q_post(5, 10, 16)
    asm.fmul_2d(4, 2, 17)  # mr * exp(-b2j)
    asm.bsl_16b(3, 4, 2)
    asm.str_q_post(3, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", cat_bi)

    asm.label(cat_b_next)
    asm.add_imm(28, 28, 1)
    asm.b(cat_b_loop)

    # Step C: ey_ref = mu_ref / (1 + q_ref)
    asm.label(cat_c_start)
    asm.ldr_q_lit(18, c_one2)
    asm.ldr(10, 20, 120)  # q_ref
    asm.add(11, 10, 22)  # mu_ref
    asm.add(12, 11, 22)  # ey_ref
    asm.lsr_imm(13, 21, 1)
    cat_ci = f"{fn_label}_cat_ci"
    asm.label(cat_ci)
    asm.ldr_q_post(0, 10, 16)
    asm.ldr_q_post(1, 11, 16)
    asm.fadd_2d(0, 18, 0)
    asm.fdiv_2d(1, 1, 0)
    asm.str_q_post(1, 12, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", cat_ci)

    # Step D: for each j in k..P-1 with cat_group[j] == g, compute AME(j vs ref)
    asm.mov(28, 25)  # j = k
    cat_d_loop = f"{fn_label}_cat_d"
    cat_d_next = f"{fn_label}_cat_dn"
    asm.label(cat_d_loop)
    asm.cmp(28, 23)
    asm.b_cond("hs", k_next)
    asm.ldr(9, 20, 112)
    asm.ldrb_reg(9, 9, 28)
    asm.cmp(9, 27)
    asm.b_cond("ne", cat_d_next)

    asm.ldr(9, 20, 48)  # beta1
    asm.ldr_d_reg_lsl3(0, 9, 28)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(16, 0, 0)  # v16 = exp(-b1j)

    asm.ldr(9, 20, 56)  # beta2
    asm.ldr_d_reg_lsl3(0, 9, 28)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(17, 0, 0)  # v17 = exp(+b2j)

    asm.ldr_q_lit(18, c_one2)
    asm.movi_v16b(19, 0)  # acc
    asm.ldr(9, 20, 8)  # w_ptr
    asm.ldr(10, 20, 120)  # q_ref
    asm.add(11, 10, 22)  # mu_ref
    asm.add(12, 11, 22)  # ey_ref
    asm.lsr_imm(13, 21, 1)
    cat_di = f"{fn_label}_cat_di"
    asm.label(cat_di)
    asm.ldr_q_post(0, 9, 16)  # w
    asm.ldr_q_post(1, 10, 16)  # q_ref
    asm.ldr_q_post(2, 11, 16)  # mu_ref
    asm.ldr_q_post(3, 12, 16)  # ey_ref
    asm.fmul_2d(1, 1, 16)  # q_j
    asm.fmul_2d(2, 2, 17)  # mu_j
    asm.fadd_2d(1, 18, 1)  # 1 + q_j
    asm.fdiv_2d(2, 2, 1)  # ey_j
    asm.fsub_2d(2, 2, 3)  # ey_j - ey_ref
    asm.fmla_2d(19, 0, 2)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", cat_di)

    asm.faddp_d(0, 19)
    asm.ldr_d(1, SP, 0)  # w_tot
    asm.fdiv_d(0, 0, 1)
    asm.ldr(9, 20, 104)
    asm.str_d_reg_lsl3(0, 9, 28)

    asm.label(cat_d_next)
    asm.add_imm(28, 28, 1)
    asm.b(cat_d_loop)

    asm.label(k_next)
    asm.add_imm(25, 25, 1)
    asm.b(k_loop)

    asm.label(done_lbl)
    asm.ldr(28, SP, 8)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_heapsort_and_summarize_boot(asm: Arm64Asm) -> None:
    """Emit `_heapsort_f64(arr, n)` and `_summarize_boot(arr, B, se_ptr, lo_ptr, hi_ptr)`."""
    # _heapsort_f64(x0 = arr, x1 = n)
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    hs_done = "_hs_done"
    asm.b_cond("lo", hs_done)

    # Heapify phase: start = n/2 down to 1
    asm.lsr_imm(9, 1, 1)  # start
    h1_loop = "_hs_h1_loop"
    h1_sift = "_hs_h1_sift"
    h1_next = "_hs_h1_next"
    h1_done = "_hs_h1_done"

    asm.label(h1_loop)
    asm.cbz(9, h1_done)
    asm.sub_imm(10, 9, 1)  # root = start - 1
    asm.label(h1_sift)
    asm.lsl_imm(11, 10, 1)
    asm.add_imm(11, 11, 1)  # child = 2*root + 1
    asm.cmp(11, 1)
    asm.b_cond("hs", h1_next)
    asm.add_imm(12, 11, 1)  # right = child + 1
    asm.cmp(12, 1)
    asm.b_cond("hs", "_hs_h1_noright")
    asm.ldr_d_reg_lsl3(0, 0, 11)
    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_h1_noright")
    asm.mov(11, 12)
    asm.label("_hs_h1_noright")
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 0, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", h1_next)
    asm.str_d_reg_lsl3(1, 0, 10)
    asm.str_d_reg_lsl3(0, 0, 11)
    asm.mov(10, 11)
    asm.b(h1_sift)
    asm.label(h1_next)
    asm.sub_imm(9, 9, 1)
    asm.b(h1_loop)

    # Extract phase: end = n - 1 down to 1
    asm.label(h1_done)
    asm.sub_imm(9, 1, 1)  # end
    h2_loop = "_hs_h2_loop"
    h2_sift = "_hs_h2_sift"
    h2_next = "_hs_h2_next"
    asm.label(h2_loop)
    asm.cbz(9, hs_done)
    asm.ldr_d_reg_lsl3(0, 0, 9)
    asm.ldr_d(1, 0, 0)
    asm.str_d_reg_lsl3(1, 0, 9)
    asm.str_d(0, 0, 0)
    asm.movz(10, 0)  # root = 0
    asm.label(h2_sift)
    asm.lsl_imm(11, 10, 1)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 9)
    asm.b_cond("hs", h2_next)
    asm.add_imm(12, 11, 1)
    asm.cmp(12, 9)
    asm.b_cond("hs", "_hs_h2_noright")
    asm.ldr_d_reg_lsl3(0, 0, 11)
    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_h2_noright")
    asm.mov(11, 12)
    asm.label("_hs_h2_noright")
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 0, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", h2_next)
    asm.str_d_reg_lsl3(1, 0, 10)
    asm.str_d_reg_lsl3(0, 0, 11)
    asm.mov(10, 11)
    asm.b(h2_sift)
    asm.label(h2_next)
    asm.sub_imm(9, 9, 1)
    asm.b(h2_loop)

    asm.label(hs_done)
    asm.ret()

    # _summarize_boot(x0=arr, x1=B (>=2), x2=se_ptr, x3=lo_ptr, x4=hi_ptr)
    c_zero = asm.add_f64_const("_sb_zero", 0.0)
    c_qlo = asm.add_f64_const("_sb_qlo", 0.025)
    c_qhi = asm.add_f64_const("_sb_qhi", 0.975)

    asm.label("_summarize_boot")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 0)  # arr
    asm.mov(21, 1)  # B
    asm.mov(22, 2)  # se_ptr
    asm.mov(23, 3)  # lo_ptr
    asm.mov(24, 4)  # hi_ptr

    # mean
    asm.ldr_d_lit(0, c_zero)
    asm.movz(9, 0)
    m_loop = "_sb_mloop"
    asm.label(m_loop)
    asm.ldr_d_reg_lsl3(1, 20, 9)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", m_loop)
    asm.ucvtf_d_x(2, 21)
    asm.fdiv_d(0, 0, 2)  # d0 = mean

    # sum of squared deviations
    asm.ldr_d_lit(3, c_zero)
    asm.movz(9, 0)
    s_loop = "_sb_sloop"
    asm.label(s_loop)
    asm.ldr_d_reg_lsl3(1, 20, 9)
    asm.fsub_d(1, 1, 0)
    asm.fmadd_d(3, 1, 1, 3)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 21)
    asm.b_cond("lo", s_loop)
    asm.sub_imm(9, 21, 1)
    asm.ucvtf_d_x(2, 9)  # B - 1
    asm.fdiv_d(3, 3, 2)
    asm.fsqrt_d(3, 3)
    asm.str_d(3, 22, 0)  # *se_ptr

    # Sort arr in-place
    asm.mov(0, 20)
    asm.mov(1, 21)
    asm.bl("_heapsort_f64")

    # Linear-interpolated 2.5% and 97.5% quantiles
    asm.sub_imm(9, 21, 1)
    asm.ucvtf_d_x(5, 9)  # d5 = B - 1

    for q_lbl, dst_reg, tag in ((c_qlo, 23, "lo"), (c_qhi, 24, "hi")):
        asm.ldr_d_lit(0, q_lbl)
        asm.fmul_d(0, 0, 5)  # pos = q * (B - 1)
        asm.fcvtzs_x_d(10, 0)  # idx = floor(pos)
        asm.ucvtf_d_x(1, 10)
        asm.fsub_d(2, 0, 1)  # frac = pos - idx
        asm.ldr_d_reg_lsl3(3, 20, 10)  # arr[idx]
        asm.add_imm(11, 10, 1)
        asm.cmp(11, 21)
        asm.b_cond("lo", f"_sb_{tag}_inb")
        asm.mov(11, 10)
        asm.label(f"_sb_{tag}_inb")
        asm.ldr_d_reg_lsl3(4, 20, 11)  # arr[idx+1]
        asm.fsub_d(4, 4, 3)
        asm.fmadd_d(3, 2, 4, 3)
        asm.str_d(3, dst_reg, 0)

    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
