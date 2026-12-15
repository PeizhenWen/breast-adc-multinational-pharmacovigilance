#!/usr/bin/env python3
"""
Quarterly FAERS ASCII extracts (FDA FIS portal) for event-onset dating.

openFDA drug-event JSON does not expose the FAERS event date (DEMO.EVENT_DT), so
time-to-onset cannot be derived from the openFDA cohort alone. This script pulls the
public quarterly ASCII files for 2019Q4-2026Q3, keeps only DEMO/DRUG/THER rows for
reports listing one of the four breast ADCs, records the SHA-256 of every archive,
and then deletes the archive so that only the compact subset is stored.

Outputs (in _WORK/01_raw_data/faers_quarterly/):
  adc_demo.csv.gz, adc_drug.csv.gz, adc_ther.csv.gz, QUARTERLY_MANIFEST.json
"""
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "_WORK/01_raw_data/faers_quarterly"
ZIP_DIR = OUT_DIR / "_zip_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ZIP_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = ["2019q4"] + [f"{y}q{q}" for y in range(2020, 2026) for q in (1, 2, 3, 4)] + ["2026q1", "2026q2", "2026q3"]
URL = "https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"

ADC_PATTERNS = {
    "T-DXd": ["ENHERTU", "TRASTUZUMAB DERUXTECAN", "DS-8201", "DS8201"],
    "T-DM1": ["KADCYLA", "TRASTUZUMAB EMTANSINE", "TDM1", "T-DM1"],
    "SG": ["TRODELVY", "SACITUZUMAB GOVITECAN", "IMMU-132"],
    "Dato-DXd": ["DATROWAY", "DATOPOTAMAB DERUXTECAN", "DS-1062", "DS1062"],
}


def classify(txt: str):
    for adc, pats in ADC_PATTERNS.items():
        if any(p in txt for p in pats):
            return adc
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def read_member(zf: zipfile.ZipFile, prefix: str, usecols):
    names = [n for n in zf.namelist() if re.search(rf"(^|/){prefix}\d\dQ\d\.txt$", n, re.I)]
    if not names:
        raise FileNotFoundError(f"{prefix} member missing")
    raw = zf.read(names[0])
    df = pd.read_csv(io.BytesIO(raw), sep="$", dtype=str, encoding="latin-1",
                     quoting=3, on_bad_lines="skip", low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    keep = [c for c in usecols if c in df.columns]
    return df[keep]


def remote_size(url: str) -> int:
    out = subprocess.run(["curl", "-sS", "-A", "Mozilla/5.0", "-r", "0-0", "-o", os.devnull, "-m", "30",
                          "-w", "%header{content-range}", url], capture_output=True, text=True).stdout
    m = re.search(r"/(\d+)", out)
    return int(m.group(1)) if m else -1


def download_all(parallel: int = 10):
    todo = [q for q in QUARTERS if not (OUT_DIR / f"done_{q}.flag").exists()]
    for attempt in range(5):
        pending = []
        for q in todo:
            zp = ZIP_DIR / f"faers_ascii_{q}.zip"
            size = remote_size(URL.format(q=q))
            if not (zp.exists() and size > 0 and zp.stat().st_size == size):
                pending.append(q)
            else:
                (ZIP_DIR / f"{q}.size").write_text(str(size), encoding="utf-8")
        if not pending or attempt == 4:
            return
        cmd = ["curl", "-sS", "-A", "Mozilla/5.0 (AcademicPharmacovigilanceResearch/1.0)", "--parallel",
               "--parallel-max", str(parallel), "--retry", "6", "--retry-all-errors", "--retry-delay", "5",
               "-C", "-", "--fail"]
        for q in pending:
            cmd += ["-o", str(ZIP_DIR / f"faers_ascii_{q}.zip"), URL.format(q=q)]
        print(f"[curl] attempt {attempt + 1}: downloading {len(pending)} quarters", flush=True)
        subprocess.run(cmd, check=False)


def extract_quarter(q: str, manifest: dict):
    zp = ZIP_DIR / f"faers_ascii_{q}.zip"
    size_p = ZIP_DIR / f"{q}.size"
    if not zp.exists() or not size_p.exists() or zp.stat().st_size != int(size_p.read_text()):
        print(f"[MISSING] {q}", flush=True)
        return None
    digest, nbytes = sha256(zp), zp.stat().st_size
    with zipfile.ZipFile(zp) as zf:
        drug = read_member(zf, "DRUG", ["primaryid", "caseid", "drug_seq", "role_cod", "drugname", "prod_ai"])
        txt = (drug["drugname"].fillna("") + " " + drug["prod_ai"].fillna("")).str.upper()
        drug["adc"] = txt.map(classify)
        drug = drug[drug["adc"].notna()].copy()
        pids = set(drug["primaryid"])
        demo = read_member(zf, "DEMO", ["primaryid", "caseid", "caseversion", "i_f_code", "event_dt", "init_fda_dt",
                                        "fda_dt", "rept_cod", "occp_cod", "reporter_country", "occr_country"])
        demo = demo[demo["primaryid"].isin(pids)].copy()
        ther = read_member(zf, "THER", ["primaryid", "caseid", "dsg_drug_seq", "start_dt", "end_dt", "dur", "dur_cod"])
        ther = ther[ther["primaryid"].isin(pids)].copy()
        keys = set(zip(drug["primaryid"], drug["drug_seq"]))
        ther = ther[[k in keys for k in zip(ther["primaryid"], ther["dsg_drug_seq"])]].copy()
    for df in (drug, demo, ther):
        df["quarter"] = q
    manifest[q] = {"url": URL.format(q=q), "bytes": nbytes, "sha256": digest,
                   "n_adc_drug_rows": int(len(drug)), "n_adc_reports": int(len(pids)),
                   "n_demo_rows": int(len(demo)), "n_ther_rows": int(len(ther))}
    print(f"[EXTRACT] {q}: {len(pids):,} ADC reports | DEMO {len(demo):,} | THER {len(ther):,}", flush=True)
    return drug, demo, ther


def main():
    manifest_p = OUT_DIR / "QUARTERLY_MANIFEST.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    if "--extract-only" not in sys.argv:
        download_all()
    parts = {"drug": [], "demo": [], "ther": []}
    for name in parts:
        p = OUT_DIR / f"adc_{name}.csv.gz"
        if p.exists():
            parts[name].append(pd.read_csv(p, dtype=str))
    for q in QUARTERS:
        if (OUT_DIR / f"done_{q}.flag").exists():
            continue
        res = extract_quarter(q, manifest)
        if res is None:
            continue
        for name, df in zip(("drug", "demo", "ther"), res):
            parts[name].append(df)
        for name in parts:
            pd.concat(parts[name], ignore_index=True).drop_duplicates().to_csv(
                OUT_DIR / f"adc_{name}.csv.gz", index=False, compression="gzip")
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (OUT_DIR / f"done_{q}.flag").write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
        (ZIP_DIR / f"faers_ascii_{q}.zip").unlink()
    missing = [q for q in QUARTERS if not (OUT_DIR / f"done_{q}.flag").exists()]
    manifest["_summary"] = {"quarters_requested": QUARTERS, "quarters_missing": missing,
                            "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] quarters extracted: {len(QUARTERS) - len(missing)}/{len(QUARTERS)}; missing={missing}", flush=True)


if __name__ == "__main__":
    main()
