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

echo "=== Gate 1/6: Read-only pinned MEPS 2024 HC-256 SHA-256 & LF verification ==="
"$PY" scripts/fetch_data.py --verify

echo ""
echo "=== Gate 2/6: Build raw ARM64+NEON Mach-O binary & verify hygiene ==="
"$PY" silicon/build_twopm.py
BIN_BYTES=$(stat -f%z dist/twopm_arm64)
if (( BIN_BYTES > 65536 )); then
  echo "FAIL: dist/twopm_arm64 is $BIN_BYTES B (> 65536 B)" >&2
  exit 1
fi
NM_OUT=$(nm -u dist/twopm_arm64 2>&1 | grep -vi "no symbols" || true)
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: external symbols found in dist/twopm_arm64: $NM_OUT" >&2
  exit 1
fi
codesign -vvv dist/twopm_arm64
NEON_CNT=$(otool -tvj dist/twopm_arm64 | grep -c '\.2d')
echo "  OK dist/twopm_arm64: ${BIN_BYTES} B, 0 external symbols, codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo ""
echo "=== Gate 3/6: Compile matched Scalar-C (-fno-tree-vectorize) & NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/twopm_c.c -lm -o build/twopm_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/twopm_c_simd.c -lm -o build/twopm_c_simd
echo "  OK build/twopm_c & build/twopm_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo ""
echo "=== Gate 4/6: Strict pytest hygiene, --test-math, TOCTOU-free aliasing, exit codes & Class-A parity ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo ""
echo "=== Gate 5/6: Verify benchmark receipts, visual assets, Ruff lint & LF line endings ==="
"$PY" - <<'PY'
import json, pathlib
root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
assert bench["parity"]["arm64_vs_neon_c"]["parity_class"] == "A"
assert bench["parity"]["arm64_vs_statsmodels"]["parity_class"] == "A"
assert bench["parity"]["arm64_vs_statsmodels"]["overall_max_rel"] < 1e-11
assert bench["test_math"]["exp_2d_max_rel"] < 5e-16
assert bench["test_math"]["ln_2d_max_rel"] < 5e-16
assert bench["binary_receipts"]["arm64"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["neon_c"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["scalar_c"]["cntfrq_hz"] > 0
png = root / "assets" / "twopm_benchmark.png"
jpg = root / "assets" / "header.jpg"
assert png.exists() and png.stat().st_size > 20_000, "Missing/invalid assets/twopm_benchmark.png"
assert jpg.exists() and jpg.stat().st_size > 15_000, "Missing/invalid assets/header.jpg"
for rel in ("data/meps_2024_twopm.csv", "data/manifest.json", "data/benchmark_results.json"):
    raw = (root / rel).read_bytes()
    assert b"\r" not in raw, f"Non-LF line ending detected in {rel}"
print(
    f"  OK benchmark_results.json + twopm_benchmark.png ({png.stat().st_size:,} B) + "
    f"header.jpg ({jpg.stat().st_size:,} B), all LF clean"
)
PY
if command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts tests
elif [[ -x "$ROOT/.venv/bin/ruff" ]]; then
  "$ROOT/.venv/bin/ruff" check silicon scripts tests
fi

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no .github/workflows) ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
echo "BILLABLE: none"
echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
