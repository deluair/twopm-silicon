"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_mmap (197), SYS_ftruncate (201), SYS_fstat64 (339).

Private immutable input snapshot:
  `emit_open_read_private_subroutine` opens the input file `O_RDONLY`, runs `fstat64(fd)`,
  enforces `min_size <= st_size <= MAX_INPUT_BYTES` (256 MiB), allocates private anonymous RW
  memory via `SYS_mmap(MAP_PRIVATE | MAP_ANON)`, and reads the entire file via a partial-read
  loop before closing the descriptor — eliminating concurrent truncation `SIGBUS` and
  post-validation TOCTOU mutation.

Zero-TOCTOU output aliasing guard & checked close:
  `emit_write_file_no_alias_subroutine` opens the output file with `O_WRONLY | O_CREAT`
  (WITHOUT `O_TRUNC`), calls `fstat64(out_fd)` on the OPENED file descriptor, verifies
  `(out_dev, out_ino) != (in_dev, in_ino)` BEFORE calling `ftruncate(out_fd, 0)`, writes
  all bytes with partial-write handling, and checks the `SYS_close(out_fd)` return status.
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# Maximum bounded private input snapshot size (256 MiB; max valid N=500k, P=32 input is ~136.5 MiB)
MAX_INPUT_BYTES = 256 * 1024 * 1024

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT = 0x0201  # O_WRONLY (0x1) | O_CREAT (0x200), NO O_TRUNC!
FILE_MODE_644 = 0o644


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc).

    Clobbers x0-x5, x16. On XNU syscall error (carry flag set), exits with `err_code`.
    """
    asm.movz(0, 0)
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_streq_subroutine(asm: Arm64Asm, fn_label: str = "_streq") -> None:
    """Compare two NUL-terminated C strings.

    Input:  x0 = s1, x1 = s2
    Output: x0 = 1 if equal, 0 otherwise. Clobbers x0-x3.
    """
    asm.label(fn_label)
    loop = f"{fn_label}_loop"
    neq = f"{fn_label}_neq"
    eq = f"{fn_label}_eq"
    asm.label(loop)
    asm.ldrb(2, 0, 0)
    asm.ldrb(3, 1, 0)
    asm.cmp(2, 3)
    asm.b_cond("ne", neq)
    asm.cbz(2, eq)
    asm.add_imm(0, 0, 1)
    asm.add_imm(1, 1, 1)
    asm.b(loop)
    asm.label(eq)
    asm.movz(0, 1)
    asm.ret()
    asm.label(neq)
    asm.movz(0, 0)
    asm.ret()


def emit_open_read_private_subroutine(asm: Arm64Asm, fn_label: str = "_open_read_private") -> None:
    """Open file O_RDONLY, fstat64 for (st_dev, st_ino, st_size), and read into private MAP_ANON RAM.

    Input:  x0 = path_ptr, x1 = min_size
    Output: x0 = buf_ptr (private anonymous RAM), x1 = file_size, x2 = st_dev (u32), x3 = st_ino (u64)
    Preserves x19-x28, FP, LR.
    Exit codes:
      2 = open / fstat64 / short-file (< min_size) / read error / unexpected EOF
      6 = file_size > MAX_INPUT_BYTES (256 MiB) or anonymous mmap allocation failure
    """
    # macOS arm64 struct stat64 offsets: st_dev=0 (4B), st_ino=8 (8B), st_size=96 (8B)
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 192)
    # Stack frame: [SP+0]=st_dev, [SP+8]=st_ino, [SP+16]=file_size, [SP+24]=buf_ptr, [SP+32..175]=stat64
    asm.mov(9, 1)  # min_size

    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    asm.mov(0, 10)
    asm.add_imm(1, SP, 32)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)

    asm.ldr_w(13, SP, 32)  # st_dev (offset 0)
    asm.ldr(14, SP, 40)  # st_ino (offset 8)
    asm.ldr(11, SP, 128)  # st_size (offset 96 -> 32 + 96 = 128)
    asm.str(13, SP, 0)
    asm.str(14, SP, 8)
    asm.str(11, SP, 16)

    # Check st_size >= min_size (signed/unsigned: reject negative st_size too via cmp_imm 0 / hs)
    ok_min = f"{fn_label}_min_ok"
    asm.cmp(11, 9)
    asm.b_cond("ge", ok_min)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_min)

    # Check bounded private copy: st_size <= MAX_INPUT_BYTES (256 MiB), else exit 6
    ok_max = f"{fn_label}_max_ok"
    asm.mov_imm64(13, MAX_INPUT_BYTES)
    asm.cmp(11, 13)
    asm.b_cond("ls", ok_max)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 6)
    asm.label(ok_max)

    # Allocate private anonymous RW buffer rounded up to 16 KiB page (exit 6 on failure)
    asm.mov_imm64(13, 16383)
    asm.add(1, 11, 13)
    asm.movn(13, 16383)
    asm.and_reg(1, 1, 13)
    asm.movz(0, 0)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 6)
    asm.label(ok_mmap)
    asm.str(0, SP, 24)  # buf_ptr

    # Partial-read-safe loop: read exact file_size bytes into private anonymous memory
    asm.mov(12, 0)  # cur_ptr
    asm.ldr(13, SP, 16)  # rem = file_size
    r_loop = f"{fn_label}_rloop"
    r_done = f"{fn_label}_rdone"
    asm.label(r_loop)
    asm.cbz(13, r_done)
    asm.mov(0, 10)
    asm.mov(1, 12)
    asm.mov(2, 13)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    ok_r = f"{fn_label}_r_ok"
    asm.b_cond("cc", ok_r)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_r)
    asm.cbnz(0, f"{fn_label}_r_nz")
    # Unexpected EOF (concurrent truncation!)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(f"{fn_label}_r_nz")
    asm.add(12, 12, 0)
    asm.sub(13, 13, 0)
    asm.b(r_loop)

    asm.label(r_done)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.ldr(0, SP, 24)  # buf_ptr
    asm.ldr(1, SP, 16)  # file_size
    asm.ldr(2, SP, 0)  # st_dev
    asm.ldr(3, SP, 8)  # st_ino
    asm.add_imm(SP, SP, 192)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_no_alias_subroutine(
    asm: Arm64Asm, fn_label: str = "_write_file_no_alias"
) -> None:
    """TOCTOU-free file write: open(O_WRONLY|O_CREAT) -> fstat64(fd) -> alias check -> ftruncate(fd,0) -> write.

    Input:
      x0 = out_path_ptr
      x1 = buf_ptr
      x2 = total_len
      x3 = in_dev (u32 zero-ext)
      x4 = in_ino (u64)
    Preserves x19-x28, FP, LR.
    Exit codes:
      4 = open error OR output fd aliases input (st_dev, st_ino) BEFORE ftruncate
      5 = fstat64 / ftruncate / write error
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 192)
    # Save arguments on stack: [SP+0]=buf_ptr, [SP+8]=total_len, [SP+16]=in_dev, [SP+24]=in_ino
    # [SP+32..175] = struct stat64 (144 B)
    asm.str(1, SP, 0)
    asm.str(2, SP, 8)
    asm.str(3, SP, 16)
    asm.str(4, SP, 24)

    # 1. fd = open(out_path, O_WRONLY | O_CREAT, 0o644) -- NO O_TRUNC!
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = out_fd

    # 2. fstat64(out_fd, SP + 32) on the OPENED fd
    asm.mov(0, 11)
    asm.add_imm(1, SP, 32)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_fstat)

    # 3. Compare (out_dev, out_ino) against (in_dev, in_ino) BEFORE truncating!
    not_alias = f"{fn_label}_not_alias"
    asm.ldr_w(9, SP, 32)  # out_dev
    asm.ldr(10, SP, 40)  # out_ino
    asm.ldr(12, SP, 16)  # in_dev
    asm.ldr(13, SP, 24)  # in_ino
    asm.cmp(9, 12)
    asm.b_cond("ne", not_alias)
    asm.cmp(10, 13)
    asm.b_cond("ne", not_alias)
    # Aliasing detected! Close fd WITHOUT truncating and exit(4)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)

    # 4. Safe to truncate now: ftruncate(out_fd, 0)
    asm.label(not_alias)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    ok_trunc = f"{fn_label}_trunc_ok"
    asm.b_cond("cc", ok_trunc)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_trunc)

    # 5. Partial-write-safe loop
    asm.ldr(9, SP, 0)  # cur_ptr
    asm.ldr(10, SP, 8)  # rem
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nz")
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nz")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    ok_close = f"{fn_label}_close_ok"
    asm.b_cond("cc", ok_close)
    emit_exit(asm, 5)
    asm.label(ok_close)
    asm.add_imm(SP, SP, 192)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64") -> None:
    """Print D0 as `[-]INT.FFFFFF` (6 decimals) to stdout using direct SYS_write."""
    scale_lbl = f"{fn_label}_scale1e6"
    half_lbl = f"{fn_label}_half"
    asm.add_f64_const(scale_lbl, 1_000_000.0)
    asm.add_f64_const(half_lbl, 0.5)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    non_neg = f"{fn_label}_nonneg"
    asm.b_cond("ge", non_neg)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(non_neg)

    asm.ldr_d_lit(1, scale_lbl)
    asm.ldr_d_lit(2, half_lbl)
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(10, 0)

    asm.mov_imm64(13, 1_000_000)
    asm.udiv(11, 10, 13)
    asm.msub(12, 11, 13, 10)

    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)

    asm.movz(8, 6)
    frac_loop = f"{fn_label}_frac_loop"
    asm.label(frac_loop)
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", frac_loop)

    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    int_loop = f"{fn_label}_int_loop"
    asm.label(int_loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, int_loop)

    no_minus = f"{fn_label}_no_minus"
    asm.cbz(9, no_minus)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_minus)

    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_u64_subroutine(asm: Arm64Asm, fn_label: str = "_print_u64") -> None:
    """Print unsigned X0 in decimal to stdout using direct SYS_write."""
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    loop = f"{fn_label}_loop"
    asm.label(loop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, loop)
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
