#!/usr/bin/env python3
"""Primary-source AHRQ MEPS 2024 HC-256 data fetcher, cleaner, and SHA-256 verifier.

Primary source (zero mock/synthetic data):
  AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated PUF (HC-256):
  https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip

By default (no flags or `--verify`), runs strictly read-only and fails closed unless
`data/manifest.json` exists, matches the exact pinned file set, and every file passes
LF (text files) and SHA-256 verification. `--verify` and `--refresh` are mutually exclusive.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MEPS_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip"

EXPECTED_FILES = frozenset(
    {
        "data/raw/h256dta.zip",
        "data/meps_2024_twopm.csv",
    }
)
ALLOWED_NON_MANIFEST_DATA_FILES = frozenset(
    {
        "data/manifest.json",
        "data/benchmark_results.json",
    }
)
TEXT_FILES = frozenset({"data/meps_2024_twopm.csv"})

COVARIATE_NAMES = [
    "intercept",
    "age_10",
    "female",
    "ins_public",
    "ins_uninsured",
    "pov_poor_near",
    "pov_low",
    "health_good",
    "health_fair_poor",
    "diabetes",
    "hypertension",
    "chd",
]
# Bitmask of binary covariates (0->1 discrete finite-difference AME); bit 0 (intercept) and bit 1 (age_10) are 0
BINARY_MASK = sum(1 << i for i in range(2, len(COVARIATE_NAMES)))


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _download(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "twopm-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dst.write_bytes(resp.read())


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        raw_manifest = MANIFEST_PATH.read_bytes()
        if b"\r" in raw_manifest:
            print("FAIL: non-LF line ending detected in data/manifest.json", file=sys.stderr)
            return 1
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except Exception as exc:
        print(f"FAIL: corrupt manifest JSON: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or set(files.keys()) != EXPECTED_FILES:
        print(
            f"FAIL: manifest file set mismatch: got {sorted(files.keys()) if isinstance(files, dict) else files}, "
            f"expected {sorted(EXPECTED_FILES)}",
            file=sys.stderr,
        )
        return 1

    for rel in sorted(EXPECTED_FILES):
        meta = files[rel]
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        raw = p.read_bytes()
        if rel in TEXT_FILES and b"\r" in raw:
            print(f"FAIL: non-LF line ending detected in {rel}", file=sys.stderr)
            return 1
        got_sha = hashlib.sha256(raw).hexdigest()
        got_sz = len(raw)
        if got_sha != meta.get("sha256") or got_sz != meta.get("bytes"):
            print(
                f"FAIL: {rel} mismatch (bytes {got_sz} vs {meta.get('bytes')}, "
                f"sha256 {got_sha} vs {meta.get('sha256')})",
                file=sys.stderr,
            )
            return 1
        print(f"  OK {rel}: {got_sz:,} B sha256={got_sha[:16]}...")

    # Exact-set filesystem check: reject ANY unexpected extra files inside data/
    allowed_all = EXPECTED_FILES | ALLOWED_NON_MANIFEST_DATA_FILES
    actual_data_files = {
        p.relative_to(ROOT).as_posix()
        for p in DATA_DIR.rglob("*")
        if p.is_file()
    }
    extra_files = sorted(actual_data_files - allowed_all)
    if extra_files:
        print(f"FAIL: unexpected unpinned file(s) in data/: {extra_files}", file=sys.stderr)
        return 1

    print(f"PASS: verified exact set of {len(EXPECTED_FILES)} pinned primary-source & derived files.")
    return 0


def refresh_data(force_download: bool = False) -> int:
    prev_files: dict[str, dict] = {}
    if MANIFEST_PATH.is_file():
        try:
            prev_files = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", {})
        except Exception:
            prev_files = {}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meps_zip = RAW_DIR / "h256dta.zip"

    if force_download or not meps_zip.is_file():
        print(f"Downloading AHRQ MEPS HC-256 (2024) from {MEPS_URL} ...")
        _download(MEPS_URL, meps_zip)
        if "data/raw/h256dta.zip" in prev_files:
            old_sha = prev_files["data/raw/h256dta.zip"].get("sha256")
            new_sha, _ = sha256_file(meps_zip)
            if old_sha and new_sha != old_sha:
                print(
                    f"NOTICE: upstream h256dta.zip SHA-256 changed: {old_sha[:16]}... -> {new_sha[:16]}...",
                    file=sys.stderr,
                )

    with zipfile.ZipFile(meps_zip) as zf:
        dta_name = [n for n in zf.namelist() if n.lower().endswith(".dta")][0]
        with zf.open(dta_name) as f:
            df = pd.read_stata(io.BytesIO(f.read()), convert_categoricals=False)

    n_raw = int(len(df))
    # Step 1: Drop zero/negative survey weight rows (PERWT24F <= 0)
    pos_w = df[df["PERWT24F"] > 0].copy()
    n_pos_weight = int(len(pos_w))
    n_zero_weight_dropped = n_raw - n_pos_weight

    # Step 2: Adult civilian non-institutionalized sample (AGELAST >= 18) because MEPS adult
    # priority chronic condition flags (HIBPDX, CHDDX) are coded -1 (INAPPLICABLE) for ages < 18.
    adults = pos_w[pos_w["AGELAST"] >= 18].copy()
    n_adults_pos_weight = int(len(adults))

    # Step 3: Resolve perceived health status across full-year panels (RTHLTH53 -> RTHLTH42 -> RTHLTH31)
    # strictly rejecting AHRQ missingness codes (-1 INAPPLICABLE, -7 REFUSED, -8 DK, -15 CANNOT BE COMPUTED)
    rth = adults["RTHLTH53"].where(adults["RTHLTH53"].isin([1, 2, 3, 4, 5]), adults["RTHLTH42"])
    rth = rth.where(rth.isin([1, 2, 3, 4, 5]), adults["RTHLTH31"])
    adults["RTHLTH"] = rth

    valid_mask = (
        adults["TOTEXP24"].notna()
        & (adults["TOTEXP24"] >= 0)
        & adults["VARSTR"].notna()
        & (adults["VARSTR"] > 0)
        & adults["VARPSU"].notna()
        & (adults["VARPSU"] > 0)
        & adults["AGELAST"].between(18, 85)
        & adults["SEX"].isin([1, 2])
        & adults["INSCOV24"].isin([1, 2, 3])
        & adults["POVCAT24"].isin([1, 2, 3, 4, 5])
        & adults["RTHLTH"].isin([1, 2, 3, 4, 5])
        & adults["DIABDX_M18"].isin([1, 2])
        & adults["HIBPDX"].isin([1, 2])
        & adults["CHDDX"].isin([1, 2])
    )
    n_missing_code_dropped = int((~valid_mask).sum())
    clean = adults[valid_mask].copy()

    # Deterministic canonical sort by (VARSTR, VARPSU, DUPERSID) so every PSU is a contiguous slice
    clean["DUPERSID"] = clean["DUPERSID"].astype(str).str.strip()
    clean["VARSTR"] = clean["VARSTR"].astype(int)
    clean["VARPSU"] = clean["VARPSU"].astype(int)
    clean = clean.sort_values(["VARSTR", "VARPSU", "DUPERSID"], kind="mergesort").reset_index(drop=True)

    # Verify zero singleton strata
    psu_counts = clean.groupby("VARSTR")["VARPSU"].nunique()
    assert int(psu_counts.min()) >= 2, f"Singleton stratum found: min PSUs={psu_counts.min()}"

    out = pd.DataFrame(
        {
            "DUPERSID": clean["DUPERSID"],
            "VARSTR": clean["VARSTR"],
            "VARPSU": clean["VARPSU"],
            "TOTEXP24": clean["TOTEXP24"].astype(np.float64),
            "PERWT24F": clean["PERWT24F"].astype(np.float64),
            "AGELAST": clean["AGELAST"].astype(int),
            "SEX": clean["SEX"].astype(int),
            "INSCOV24": clean["INSCOV24"].astype(int),
            "POVCAT24": clean["POVCAT24"].astype(int),
            "RTHLTH": clean["RTHLTH"].astype(int),
            "DIABDX_M18": clean["DIABDX_M18"].astype(int),
            "HIBPDX": clean["HIBPDX"].astype(int),
            "CHDDX": clean["CHDDX"].astype(int),
            "age_10": clean["AGELAST"].astype(np.float64) / 10.0,
            "female": (clean["SEX"] == 2).astype(int),
            "ins_public": (clean["INSCOV24"] == 2).astype(int),
            "ins_uninsured": (clean["INSCOV24"] == 3).astype(int),
            "pov_poor_near": clean["POVCAT24"].isin([1, 2]).astype(int),
            "pov_low": (clean["POVCAT24"] == 3).astype(int),
            "health_good": (clean["RTHLTH"] == 3).astype(int),
            "health_fair_poor": (clean["RTHLTH"] >= 4).astype(int),
            "diabetes": (clean["DIABDX_M18"] == 1).astype(int),
            "hypertension": (clean["HIBPDX"] == 1).astype(int),
            "chd": (clean["CHDDX"] == 1).astype(int),
        }
    )

    # Final strict finiteness & non-negativity assertions
    num_cols = [c for c in out.columns if c != "DUPERSID"]
    assert np.isfinite(out[num_cols].to_numpy(dtype=np.float64)).all()
    assert (out["TOTEXP24"] >= 0.0).all()
    assert (out["PERWT24F"] > 0.0).all()

    out_csv = DATA_DIR / "meps_2024_twopm.csv"
    out.to_csv(out_csv, index=False, lineterminator="\n", float_format="%.6f")

    files_meta = {}
    for rel in sorted(EXPECTED_FILES):
        h, sz = sha256_file(ROOT / rel)
        files_meta[rel] = {"bytes": sz, "sha256": h}
        old_meta = prev_files.get(rel)
        if isinstance(old_meta, dict) and old_meta.get("sha256") and old_meta["sha256"] != h:
            print(
                f"NOTICE: {rel} SHA-256 changed on refresh: "
                f"{old_meta['sha256'][:16]}... -> {h[:16]}...",
                file=sys.stderr,
            )

    w = out["PERWT24F"].to_numpy(dtype=np.float64)
    y = out["TOTEXP24"].to_numpy(dtype=np.float64)
    w_tot = float(w.sum())
    w_mean_y = float((w * y).sum() / w_tot)
    w_pos_rate = float((w * (y > 0)).sum() / w_tot)
    w_pos_mean = float((w[y > 0] * y[y > 0]).sum() / w[y > 0].sum())

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": "AHRQ MEPS 2024 Full-Year Consolidated Public Use File (HC-256)",
            "url": MEPS_URL,
            "dta_member": dta_name,
            "n_raw_persons": n_raw,
            "n_zero_weight_dropped": n_zero_weight_dropped,
            "n_positive_weight_all_ages": n_pos_weight,
            "n_positive_weight_adults_18plus": n_adults_pos_weight,
            "n_codebook_missing_dropped": n_missing_code_dropped,
            "n_analysis_sample": int(len(out)),
            "n_positive_spending": int((y > 0).sum()),
            "n_zero_spending": int((y == 0).sum()),
            "n_strata": int(len(psu_counts)),
            "n_psus": int(psu_counts.sum()),
            "min_psus_per_stratum": int(psu_counts.min()),
            "max_psus_per_stratum": int(psu_counts.max()),
            "weighted_adult_population": round(w_tot, 2),
            "weighted_mean_totexp_usd": round(w_mean_y, 4),
            "weighted_positive_spend_rate": round(w_pos_rate, 6),
            "weighted_conditional_mean_usd": round(w_pos_mean, 4),
            "covariates": COVARIATE_NAMES,
            "binary_mask": BINARY_MASK,
        },
        "files": files_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(files_meta)} pinned files.")
    return verify_manifest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or refresh pinned AHRQ MEPS 2024 HC-256 dataset.")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--verify", action="store_true", help="Read-only SHA-256 & LF verification (default).")
    grp.add_argument("--refresh", action="store_true", help="Download/rebuild derived CSV and manifest.")
    ap.add_argument(
        "--force-download",
        action="store_true",
        help="With --refresh, re-download h256dta.zip even if already cached.",
    )
    args = ap.parse_args()
    if args.force_download and not args.refresh:
        ap.error("--force-download requires --refresh")
    if args.refresh:
        return refresh_data(force_download=args.force_download)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
