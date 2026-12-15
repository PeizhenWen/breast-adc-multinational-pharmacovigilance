#!/usr/bin/env python3
"""
Stage 1 Complete Data Acquisition for Study:
- Official FDA USPI Drug Labels via openFDA /drug/label.json (5 labels)
- 11 Pivotal Breast ADC RCTs with posted adverseEventsModule via ClinicalTrials.gov v2
- 100% Complete case-level openFDA FAERS breast-cancer cohorts via Link rel="next"
  automated pagination (limit=100, strictly <= 39 req/min, zero sampling):
    1. T-DXd (breast cancer, all years)
    2. T-DM1 (breast cancer, all years)
    3. Sacituzumab govitecan (breast cancer, all years)
    4. Dato-DXd (all indications, so PRISMA flowchart tracks exact breast-cancer filtering)
    5. Eribulin (breast cancer, all years — non-ADC cytotoxic metastatic comparator)
    6. Trastuzumab + Taxane (breast cancer, 2020-2026 contemporary HER2 non-ADC comparator)
"""
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
FULL_DIR = RAW_DIR / "full_faers"
VAL_DIR = RAW_DIR / "validation"
FULL_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (AcademicPharmacovigilanceResearch/1.0)"}
LAST_OPENFDA_CALL = 0.0
OPENFDA_MIN_INTERVAL = 1.54  # ~39 req/min (openFDA anonymous cap = 40 req/min)


def fetch_json_with_headers(url: str, is_openfda: bool = False, max_retries: int = 6):
    global LAST_OPENFDA_CALL
    for attempt in range(max_retries):
        if is_openfda:
            elapsed = time.time() - LAST_OPENFDA_CALL
            if elapsed < OPENFDA_MIN_INTERVAL:
                time.sleep(OPENFDA_MIN_INTERVAL - elapsed)
            LAST_OPENFDA_CALL = time.time()
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body, dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"meta": {"results": {"total": 0}}, "results": []}, {}
            if e.code in (429, 500, 502, 503, 504):
                wait = min(45, 4 * (2 ** attempt))
                print(f"  [retry {attempt+1}] HTTP {e.code}, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            msg = ""
            try:
                msg = e.read().decode("utf-8")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} for {url}: {msg}")
        except Exception as e:
            wait = min(30, 3 * (2 ** attempt))
            print(f"  [retry {attempt+1}] {type(e).__name__}: {e}, sleeping {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} attempts: {url}")


def extract_next_link(headers: dict):
    link = headers.get("Link") or headers.get("link") or ""
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    return m.group(1) if m else None


def parse_age_years(age_val, unit_code):
    if age_val is None or age_val == "":
        return None
    try:
        v = float(age_val)
    except Exception:
        return None
    u = str(unit_code or "801")
    if u == "800":
        v = v * 10.0
    elif u == "801":
        pass
    elif u == "802":
        v = v / 12.0
    elif u == "803":
        v = v / 52.1775
    elif u == "804":
        v = v / 365.25
    elif u == "805":
        v = v / 8766.0
    if v < 0 or v > 115:
        return None
    return round(v, 2)


def parse_duration_days(dur_val, unit_code):
    if dur_val is None or dur_val == "":
        return None
    try:
        v = float(dur_val)
    except Exception:
        return None
    u = str(unit_code or "")
    if u == "801":
        days = v * 365.25
    elif u == "802":
        days = v * 30.4375
    elif u == "803":
        days = v * 7.0
    elif u == "804":
        days = v
    elif u == "805":
        days = v / 24.0
    elif u == "806":
        days = v / 1440.0
    else:
        return None
    if days < 0 or days > 3650:
        return None
    return round(days, 2)


def compact_record(rec: dict) -> dict:
    ps = rec.get("primarysource") or {}
    pat = rec.get("patient") or {}
    drugs_out = []
    for d in pat.get("drug") or []:
        asub = d.get("activesubstance") or {}
        ofda = d.get("openfda") or {}
        g_list = ofda.get("generic_name")
        drugs_out.append({
            "name": d.get("medicinalproduct"),
            "sub": asub.get("activesubstancename"),
            "gen": g_list[0] if isinstance(g_list, list) and g_list else None,
            "char": d.get("drugcharacterization"),
            "ind": d.get("drugindication"),
            "start": d.get("drugstartdate"),
            "start_fmt": d.get("drugstartdateformat"),
            "end": d.get("drugenddate"),
            "end_fmt": d.get("drugenddateformat"),
            "dur_days": parse_duration_days(d.get("drugtreatmentduration"), d.get("drugtreatmentdurationunit")),
            "action": d.get("actiondrug"),
        })
    rx_out = []
    for r in pat.get("reaction") or []:
        rx_out.append({
            "pt": r.get("reactionmeddrapt"),
            "out": r.get("reactionoutcome"),
        })
    wt = None
    if pat.get("patientweight") not in (None, ""):
        try:
            w = float(pat["patientweight"])
            if 15 <= w <= 300:
                wt = round(w, 1)
        except Exception:
            pass
    return {
        "id": rec.get("safetyreportid"),
        "ver": rec.get("safetyreportversion"),
        "comp": rec.get("companynumb"),
        "dup": rec.get("duplicate"),
        "rdate": rec.get("receivedate"),
        "rcpt": rec.get("receiptdate"),
        "ser": rec.get("serious"),
        "death": rec.get("seriousnessdeath"),
        "lt": rec.get("seriousnesslifethreatening"),
        "hosp": rec.get("seriousnesshospitalization"),
        "disab": rec.get("seriousnessdisabling"),
        "oc": rec.get("occurcountry"),
        "rc": ps.get("reportercountry") or rec.get("primarysourcecountry"),
        "qual": ps.get("qualification"),
        "sex": pat.get("patientsex"),
        "age": parse_age_years(pat.get("patientonsetage"), pat.get("patientonsetageunit")),
        "wt": wt,
        "drugs": drugs_out,
        "rx": rx_out,
    }


def download_ctgov_pivotal():
    out_path = VAL_DIR / "ctgov_pivotal_breast_adc_rcts.json"
    if out_path.exists() and out_path.stat().st_size > 10000:
        print("[SKIP] CT.gov pivotal RCTs already exist", flush=True)
        return
    trials = [
        ("DESTINY-Breast01", "NCT03248492", "T-DXd"),
        ("DESTINY-Breast02", "NCT03523585", "T-DXd"),
        ("DESTINY-Breast03", "NCT03529110", "T-DXd_vs_T-DM1"),
        ("DESTINY-Breast04", "NCT03734029", "T-DXd"),
        ("DESTINY-Breast06", "NCT04494425", "T-DXd"),
        ("EMILIA", "NCT00829166", "T-DM1"),
        ("KATHERINE", "NCT01772472", "T-DM1"),
        ("TH3RESA", "NCT01419197", "T-DM1"),
        ("ASCENT", "NCT02574455", "SG"),
        ("TROPiCS-02", "NCT03901339", "SG"),
        ("TROPION-Breast01", "NCT05104866", "Dato-DXd"),
    ]
    out = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "trials": {}}
    for name, nct, drug in trials:
        print(f"[CT.gov] Pulling {name} ({nct})...", flush=True)
        d, _ = fetch_json_with_headers(f"https://clinicaltrials.gov/api/v2/studies/{nct}", is_openfda=False)
        ps = d.get("protocolSection", {})
        rs = d.get("resultsSection", {})
        ae = rs.get("adverseEventsModule", {})
        out["trials"][name] = {
            "nct": nct,
            "drug_class": drug,
            "title": ps.get("identificationModule", {}).get("briefTitle"),
            "phase": ps.get("designModule", {}).get("phases"),
            "enrollment": ps.get("designModule", {}).get("enrollmentInfo"),
            "start_date": ps.get("statusModule", {}).get("startDateStruct"),
            "primary_completion": ps.get("statusModule", {}).get("primaryCompletionDateStruct"),
            "eventGroups": ae.get("eventGroups", []),
            "seriousEvents": ae.get("seriousEvents", []),
            "otherEvents": ae.get("otherEvents", []),
        }
        time.sleep(0.15)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 11 pivotal CT.gov RCT SAE/OAE tables -> {out_path.name}", flush=True)


def download_fda_uspi_labels():
    out_path = VAL_DIR / "fda_uspi_breast_adc_labels.json"
    if out_path.exists() and out_path.stat().st_size > 10000:
        print("[SKIP] FDA USPI labels already exist", flush=True)
        return
    brands = {
        "T-DXd": "ENHERTU",
        "T-DM1": "KADCYLA",
        "SG": "TRODELVY",
        "Dato-DXd": "DATROWAY",
        "Eribulin": "HALAVEN",
    }
    out = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "labels": {}}
    for drug, brand in brands.items():
        print(f"[USPI] Pulling {brand} ({drug})...", flush=True)
        u = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(f'openfda.brand_name:"{brand}"') + "&limit=1"
        d, _ = fetch_json_with_headers(u, is_openfda=True)
        res = (d.get("results") or [{}])[0]
        out["labels"][drug] = {
            "brand": brand,
            "effective_time": res.get("effective_time"),
            "spl_id": (res.get("openfda", {}).get("spl_id") or [None])[0],
            "application_number": res.get("openfda", {}).get("application_number"),
            "boxed_warning": res.get("boxed_warning"),
            "warnings_and_cautions": res.get("warnings_and_cautions"),
            "adverse_reactions": res.get("adverse_reactions"),
            "clinical_studies": res.get("clinical_studies"),
        }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 5 FDA USPI labels -> {out_path.name}", flush=True)


def download_openfda_cursor(label: str, search_query: str, out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 1000:
        with gzip.open(out_path, "rt", encoding="utf-8") as f:
            existing = json.load(f)
        print(f"[SKIP] {label}: already exists ({len(existing['records'])} records)", flush=True)
        return {"label": label, "n_raw": len(existing["records"]), "last_updated": existing.get("openfda_last_updated")}

    url = f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(search_query)}&limit=100"
    all_records = []
    meta_last_updated = None
    expected_total = None
    page = 0
    while url:
        d, hdrs = fetch_json_with_headers(url, is_openfda=True)
        if page == 0:
            meta_last_updated = d.get("meta", {}).get("last_updated")
            expected_total = d.get("meta", {}).get("results", {}).get("total", 0)
            print(f"[PULL] {label}: expected_total={expected_total} (last_updated={meta_last_updated})", flush=True)
        batch = d.get("results") or []
        if not batch:
            break
        for rec in batch:
            all_records.append(compact_record(rec))
        page += 1
        if page % 20 == 0:
            print(f"  {label}: fetched {len(all_records)}/{expected_total}...", flush=True)
        url = extract_next_link(hdrs)
        if len(batch) < 100:
            break

    payload = {
        "label": label,
        "query": search_query,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "openfda_last_updated": meta_last_updated,
        "expected_total": expected_total,
        "n_raw": len(all_records),
        "records": all_records,
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[DONE] {label}: saved {len(all_records)}/{expected_total} records -> {out_path.name}", flush=True)
    return {"label": label, "n_raw": len(all_records), "expected_total": expected_total, "last_updated": meta_last_updated}


def main():
    t0 = time.time()
    # 1. Fast external validation downloads first
    download_ctgov_pivotal()
    download_fda_uspi_labels()

    # 2. Check Trastuzumab+Taxane contemporary (2020-2026) count to confirm budget
    bc_filter = ' AND patient.drug.drugindication:"BREAST"'
    q_tt_base = '(patient.drug.medicinalproduct:"HERCEPTIN" OR patient.drug.medicinalproduct:"TRASTUZUMAB") AND (patient.drug.medicinalproduct:"PACLITAXEL" OR patient.drug.medicinalproduct:"DOCETAXEL" OR patient.drug.medicinalproduct:"TAXOL" OR patient.drug.medicinalproduct:"TAXOTERE")' + bc_filter
    tt_window = "receivedate:[20200101 TO 20261231]"
    d_tt, _ = fetch_json_with_headers(
        f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(f'({q_tt_base}) AND {tt_window}')}&limit=1",
        is_openfda=True,
    )
    tt_n = d_tt.get("meta", {}).get("results", {}).get("total", 0)
    print(f"[CHECK] Trastuzumab+Taxane breast 2020-2026: {tt_n}", flush=True)
    if tt_n > 18000:
        tt_window = "receivedate:[20210101 TO 20261231]"
        d_tt2, _ = fetch_json_with_headers(
            f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(f'({q_tt_base}) AND {tt_window}')}&limit=1",
            is_openfda=True,
        )
        tt_n = d_tt2.get("meta", {}).get("results", {}).get("total", 0)
        print(f"[CHECK] Trastuzumab+Taxane breast 2021-2026: {tt_n}", flush=True)

    # 3. Complete case-level FAERS downloads
    cohorts = [
        (
            "dato_dxd_all",
            '(patient.drug.medicinalproduct:"DATROWAY" OR patient.drug.openfda.generic_name:"DATOPOTAMAB DERUXTECAN-DLNK" OR patient.drug.medicinalproduct:"DATOPOTAMAB DERUXTECAN" OR patient.drug.activesubstance.activesubstancename:"DATOPOTAMAB DERUXTECAN")',
        ),
        (
            "sg_breast",
            '(patient.drug.medicinalproduct:"TRODELVY" OR patient.drug.openfda.generic_name:"SACITUZUMAB GOVITECAN-HZIY" OR patient.drug.medicinalproduct:"SACITUZUMAB GOVITECAN" OR patient.drug.activesubstance.activesubstancename:"SACITUZUMAB GOVITECAN")' + bc_filter,
        ),
        (
            "eribulin_breast",
            '(patient.drug.medicinalproduct:"HALAVEN" OR patient.drug.openfda.generic_name:"ERIBULIN MESYLATE" OR patient.drug.medicinalproduct:"ERIBULIN" OR patient.drug.activesubstance.activesubstancename:"ERIBULIN")' + bc_filter,
        ),
        (
            "t_dm1_breast",
            '(patient.drug.medicinalproduct:"KADCYLA" OR patient.drug.openfda.generic_name:"ADO-TRASTUZUMAB EMTANSINE" OR patient.drug.medicinalproduct:"TRASTUZUMAB EMTANSINE" OR patient.drug.activesubstance.activesubstancename:"TRASTUZUMAB EMTANSINE")' + bc_filter,
        ),
        (
            "t_dxd_breast",
            '(patient.drug.medicinalproduct:"ENHERTU" OR patient.drug.openfda.generic_name:"FAM-TRASTUZUMAB DERUXTECAN-NXKI" OR patient.drug.medicinalproduct:"TRASTUZUMAB DERUXTECAN" OR patient.drug.activesubstance.activesubstancename:"TRASTUZUMAB DERUXTECAN")' + bc_filter,
        ),
        (
            "trastuzumab_taxane_breast_contemporary",
            f"({q_tt_base}) AND {tt_window}",
        ),
    ]

    summary = []
    for label, q in cohorts:
        out_p = FULL_DIR / f"{label}.json.gz"
        info = download_openfda_cursor(label, q, out_p)
        summary.append(info)

    # 4. Write SHA-256 lock for all raw data
    sha_map = {}
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            rel = str(p.relative_to(RAW_DIR))
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for ch in iter(lambda: f.read(1 << 20), b""):
                    h.update(ch)
            sha_map[rel] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    (BASE_DIR / "_WORK/06_verification/raw_data_sha256.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "files": sha_map}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== ALL STAGE-1 DOWNLOADS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    for s in summary:
        print(" ", s, flush=True)


if __name__ == "__main__":
    main()
