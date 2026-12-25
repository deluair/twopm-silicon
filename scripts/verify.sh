#!/usr/bin/env bash
# Mandatory 6-Gate Local Verification Pipeline for twopm-silicon (100% local, $0 CI spend).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "=== Gate 1/6: Read-only pinned MEPS 2024 HC-256 exact-set SHA-256 & LF verification ==="
"$PY" scripts/fetch_data.py --verify

echo ""
echo "=== Gate 2/6: Build raw ARM64+NEON Mach-O binary & verify hygiene ==="
"$PY" silicon/build_twopm.py
BIN_BYTES=$(stat -f%z dist/twopm_arm64)
if (( BIN_BYTES > 65536 )); then
  echo "FAIL: dist/twopm_arm64 is $BIN_BYTES B (> 65536 B)" >&2
  exit 1
fi
# Unmasked nm -u check: non-zero exit fails immediately under set -e
NM_RAW=$(nm -u dist/twopm_arm64 2>&1)
NM_SYMS=$(printf '%s\n' "$NM_RAW" | grep -vi "no symbols" | grep -v '^[[:space:]]*$' || true)
if [[ -n "$NM_SYMS" ]]; then
  echo "FAIL: external symbols found in dist/twopm_arm64: $NM_SYMS" >&2
  exit 1
fi
codesign -vvv dist/twopm_arm64
NEON_CNT=$(otool -tvj dist/twopm_arm64 | grep -c '\.2d')
echo "  OK dist/twopm_arm64: ${BIN_BYTES} B, 0 external symbols (nm rc=0), codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo ""
echo "=== Gate 3/6: Compile fair Scalar-C (-fno-tree-vectorize) & NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/twopm_c.c -lm -o build/twopm_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/twopm_c_simd.c -lm -o build/twopm_c_simd
echo "  OK build/twopm_c & build/twopm_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo ""
echo "=== Gate 4/6: Strict pytest hygiene, --test-math (incl. subnormals), aliasing, exit 1..8 & parity ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo ""
echo "=== Gate 5/6: Verify benchmark receipts, README-vs-JSON consistency, visual assets, Ruff & LF ==="
"$PY" - <<'PY'
import hashlib, json, pathlib, subprocess
root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
readme = (root / "README.md").read_text(encoding="utf-8")

# 1. Verify current binary matches benchmark_results.json receipts
arm_bin = root / "dist" / "twopm_arm64"
arm_bytes = arm_bin.stat().st_size
arm_sha = hashlib.sha256(arm_bin.read_bytes()).hexdigest()
dis = subprocess.check_output(["otool", "-tvj", str(arm_bin)], text=True)
insns = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
neon_cnt = sum(1 for ln in insns if ".2d" in ln)
rec = bench["binary_receipts"]["arm64"]
assert rec["bytes"] == arm_bytes, f"JSON bytes {rec['bytes']} != built {arm_bytes}"
assert rec["sha256"] == arm_sha, f"JSON sha256 {rec['sha256']} != built {arm_sha}"
assert rec["instruction_count"] == len(insns), f"JSON insns {rec['instruction_count']} != {len(insns)}"
assert rec["neon_2d_count"] == neon_cnt, f"JSON neon_2d {rec['neon_2d_count']} != {neon_cnt}"

# 2. Verify parity and direct math accuracy
assert bench["parity"]["arm64_vs_neon_c"]["parity_class"] == "A"
assert bench["parity"]["arm64_vs_scalar_c"]["parity_class"] == "A"
assert bench["parity"]["arm64_vs_statsmodels"]["parity_class"] == "A"
assert bench["parity"]["arm64_vs_statsmodels"]["core_point_max_rel"] < 1e-11
assert bench["test_math"]["exp_2d_max_rel"] < 5e-16
assert bench["test_math"]["ln_2d_max_rel"] < 5e-16
assert bench["test_math"]["ln_2d_subnormal_max_ulp"] <= 2.0
assert bench["binary_receipts"]["arm64"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["neon_c"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["scalar_c"]["cntfrq_hz"] > 0

# 3. Verify README-vs-JSON numerical consistency (zero stale/mismatched receipts)
est = bench["estimates"]
w0 = bench["workloads"]["point_and_diagnostics_b0"]
w5 = bench["workloads"]["raowu_b500"]
by_cov = {r["name"]: r for r in est["covariate_table"]}
required_tokens = [
    f"{arm_bytes:,} bytes",
    f"{len(insns):,} instructions",
    f"{neon_cnt} genuine 128-bit FP64 NEON",
    f"{arm_sha[:16]}",
    f"{est['park_lambda']:.6f}",
    f"{est['park_lambda_ci_lo']:.4f}",
    f"{est['park_lambda_ci_hi']:.4f}",
    f"{est['link_b2_z']:.4f}",
    f"{est['link_b2_ci_lo']:.4f}",
    f"{est['link_b2_ci_hi']:.4f}",
    f"${est['pred_mean_y_usd']:,.2f}",
    f"${est['obs_mean_y_usd']:,.2f}",
    f"-${abs(by_cov['ins_uninsured']['ame_usd']):,.2f}",
    f"-${abs(by_cov['ins_public']['ame_usd']):,.2f}",
    f"+${by_cov['health_good']['ame_usd']:,.2f}",
    f"+${by_cov['health_fair_poor']['ame_usd']:,.2f}",
    f"{w0['median_ms']['arm64']:,.2f} ms",
    f"{w0['median_ms']['neon_c']:,.2f} ms",
    f"{w0['median_ms']['scalar_c']:,.2f} ms",
    f"{w0['median_ms']['python']:,.2f} ms",
    f"{w5['median_ms']['arm64']:,.2f} ms",
    f"{w5['median_ms']['neon_c']:,.2f} ms",
    f"{w5['median_ms']['scalar_c']:,.2f} ms",
    f"{w5['median_ms']['python']:,.2f} ms",
    f"{w0['speedup_arm64_vs_neon_c']:.2f}×",
    f"{w5['speedup_arm64_vs_neon_c']:.2f}×",
    f"{bench['parity']['arm64_vs_neon_c']['overall_max_rel']:.2e}",
]
missing = [tok for tok in required_tokens if tok not in readme]
assert not missing, f"README.md out of sync with benchmark_results.json; missing tokens: {missing}"

# 4. Verify visual assets & strict LF line endings
png = root / "assets" / "twopm_benchmark.png"
jpg = root / "assets" / "header.jpg"
assert png.exists() and png.stat().st_size > 20_000, "Missing/invalid assets/twopm_benchmark.png"
assert jpg.exists() and jpg.stat().st_size > 15_000, "Missing/invalid assets/header.jpg"
for rel in ("data/meps_2024_twopm.csv", "data/manifest.json", "data/benchmark_results.json", "README.md"):
    raw = (root / rel).read_bytes()
    assert b"\r" not in raw, f"Non-LF line ending detected in {rel}"
print(
    f"  OK benchmark_results.json + README receipt parity + twopm_benchmark.png ({png.stat().st_size:,} B) + "
    f"header.jpg ({jpg.stat().st_size:,} B), all LF clean"
)
PY

if [[ -x "$ROOT/.venv/bin/ruff" ]]; then
  "$ROOT/.venv/bin/ruff" check silicon scripts tests
elif [[ -x "$(dirname "$PY")/ruff" ]]; then
  "$(dirname "$PY")/ruff" check silicon scripts tests
elif command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check silicon scripts tests
else
  echo "FAIL: ruff (or uvx) is required for Gate 5 lint verification but was not found" >&2
  exit 1
fi
echo "  OK ruff check passed"

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no .github/workflows) ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
echo "BILLABLE: none"
echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
