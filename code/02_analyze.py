#!/usr/bin/env python3
"""
Stage 1 Full De-Confounded 2x2 Target-vs-Payload Pharmacovigilance &
East-vs-West Fatal Toxicity Disparity Engine for Study.

Outputs:
  - _WORK/03_results/master_results.json  (single frozen source of truth)
  - _WORK/05_tables/table_*.csv           (clean tabular exports)
  - _WORK/06_verification/python_requirements.lock
"""
import gzip
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
FULL_DIR = BASE_DIR / "_WORK/01_raw_data/full_faers"
VAL_DIR = BASE_DIR / "_WORK/01_raw_data/validation"
RES_DIR = BASE_DIR / "_WORK/03_results"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(20261211)


def r_hu(val, ndigits=2):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# 1. Exact Drug, Indication, Medication-Error integrity_guard, and Toxicity Lexicons
# ---------------------------------------------------------------------------
DRUG_PATTERNS = {
    "T-DXd": ["ENHERTU", "TRASTUZUMAB DERUXTECAN", "FAM-TRASTUZUMAB DERUXTECAN", "DS-8201", "DS8201"],
    "T-DM1": ["KADCYLA", "TRASTUZUMAB EMTANSINE", "ADO-TRASTUZUMAB EMTANSINE", "TDM1", "T-DM1"],
    "SG": ["TRODELVY", "SACITUZUMAB GOVITECAN", "IMMU-132"],
    "Dato-DXd": ["DATROWAY", "DATOPOTAMAB DERUXTECAN", "DS-1062", "DS1062"],
    "Eribulin": ["HALAVEN", "ERIBULIN"],
    "Trastuzumab_plain": ["HERCEPTIN", "TRASTUZUMAB", "KANJINTI", "OGIVRI", "TRAZIMERA", "HERZUMA", "ONTRUZANT", "PHESGO"],
    "Taxane": ["PACLITAXEL", "DOCETAXEL", "TAXOL", "TAXOTERE", "ABRAXANE", "NAB-PACLITAXEL"],
}

CONCOM_PATTERNS = {
    "anthracycline": ["DOXORUBICIN", "EPIRUBICIN", "DAUNORUBICIN", "IDARUBICIN", "MITOXANTRONE", "ADRIAMYCIN", "DOXIL", "CAELYX"],
    "ici": ["PEMBROLIZUMAB", "KEYTRUDA", "ATEZOLIZUMAB", "TECENTRIQ", "NIVOLUMAB", "OPDIVO", "DURVALUMAB", "IMFINZI", "IPILIMUMAB", "AVELUMAB", "CEMIPLIMAB", "TORIPALIMAB", "SINTILIMAB", "CAMRELIZUMAB"],
    "cdk46i": ["PALBOCICLIB", "IBRANCE", "RIBOCICLIB", "KISQALI", "ABEMACICLIB", "VERZENIO", "VERZENIOS"],
    "her2_non_adc": ["HERCEPTIN", "TRASTUZUMAB", "PERTUZUMAB", "PERJETA", "PHESGO", "TUCATINIB", "TUKYSA", "LAPATINIB", "TYKERB", "NERATINIB", "MARGETUXIMAB"],
    "radiation_ind": ["RADIOTHERAPY", "RADIATION THERAPY", "RADIATION", "IRRADIATION"],
    "steroid": ["DEXAMETHASONE", "PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "HYDROCORTISONE"],
    "gcsf": ["FILGRASTIM", "PEGFILGRASTIM", "LENOGRASTIM", "NEULASTA", "NEUPOGEN", "ZARXIO", "UDENYCA", "FULPHILA", "ZIEXTENZO"],
}

BREAST_IND_RE = re.compile(
    r"BREAST|MAMMARY|DUCTAL CARCINOMA|LOBULAR CARCINOMA|HER2[\s-]*(POSITIVE|LOW|NEGATIVE)|TRIPLE NEGATIVE|TNBC|PAGET'?S DISEASE OF NIPPLE",
    re.I,
)
NON_BREAST_CANCER_RE = re.compile(
    r"NON-SMALL CELL LUNG|SMALL CELL LUNG|LUNG CANCER|LUNG NEOPLASM|LUNG ADENOCARCINOMA|LUNG CARCINOMA|"
    r"GASTRIC|STOMACH CANCER|GASTROOESOPHAGEAL|OESOPHAGEAL|ESOPHAGEAL|UROTHELIAL|BLADDER CANCER|"
    r"COLORECTAL|COLON CANCER|RECTAL CANCER|PROSTATE CANCER|OVARIAN CANCER|ENDOMETRIAL|CERVICAL CANCER|"
    r"HEPATOCELLULAR|PANCREATIC|RENAL CELL|MELANOMA|GLIOBLASTOMA|SALIVARY GLAND|BILIARY TRACT|CHOLANGIOCARCINOMA",
    re.I,
)

# MedDRA Medication Errors & Product Use Issues SMQ/HLT exclusion integrity_guard (vs Study)
MED_ERROR_RE = re.compile(
    r"MEDICATION ERROR|OFF LABEL|UNAPPROVED INDICATION|PRODUCT USE|INCORRECT DOSE|INAPPROPRIATE SCHEDULE|"
    r"OVERDOSE|UNDERDOSE|WRONG PRODUCT|WRONG DRUG|WRONG TECHNIQUE|WRONG ROUTE|WRONG STRENGTH|WRONG DOSE|"
    r"ADMINISTRATION ERROR|PREPARATION ERROR|PRESCRIBING ERROR|DISPENSING ERROR|STORAGE ERROR|"
    r"EXPIRED PRODUCT|INTERCEPTED|LABEL CONFUSION|DOSE OMISSION|THERAPY INTERRUPTED|NONCOMPLIANCE|"
    r"INTENTIONAL.*MISUSE|PRODUCT SUBSTITUTION|EXTRA DOSE|POOR QUALITY PRODUCT|NO ADVERSE EVENT|"
    r"PRODUCT QUALITY ISSUE|DEVICE USE ERROR|ACCIDENTAL EXPOSURE|CIRCUMSTANCE OR INFORMATION CAPABLE OF LEADING|"
    r"DRUG DOSE TITRATION NOT PERFORMED|PRODUCT PRESCRIBING|CONTRAINDICATED PRODUCT|DRUG DISPENSING|"
    r"PRODUCT COMPLAINT|PRODUCT DISTRIBUTION|INCOMPLETE COURSE OF THERAPY|THERAPY CESSATION|TREATMENT DISCONTINUED",
    re.I,
)

PROGRESSION_PT_SET = {
    "disease progression",
    "malignant neoplasm progression",
    "neoplasm progression",
    "breast cancer progression",
    "cancer progression",
    "tumour progression",
    "tumor progression",
    "metastatic neoplasm",
    "breast cancer metastatic",
    "breast cancer recurrent",
    "condition aggravated",
}

# 6 Pre-Specified Clinical Organ-Toxicity Axes (exact MedDRA PT sets, lowercased)
TOX_AXES = {
    "ILD": {
        "interstitial lung disease", "pneumonitis", "pulmonary fibrosis", "organising pneumonia",
        "organizing pneumonia", "acute interstitial pneumonitis", "idiopathic pulmonary fibrosis",
        "alveolitis", "allergic alveolitis", "bronchiolitis obliterans", "diffuse alveolar damage",
        "eosinophilic pneumonia", "fibrosing alveolitis", "hypersensitivity pneumonitis",
        "idiopathic interstitial pneumonia", "interstitial pneumonia", "immune-mediated lung disease",
        "immune-mediated pneumonitis", "radiation pneumonitis", "acute respiratory distress syndrome",
        "pulmonary toxicity", "lung infiltration", "cryptogenic organising pneumonia",
    },
    "Cardiotox": {
        "ejection fraction decreased", "cardiac failure", "cardiac failure congestive",
        "cardiac failure acute", "cardiac failure chronic", "left ventricular dysfunction",
        "left ventricular failure", "cardiomyopathy", "cardiotoxicity", "systolic dysfunction",
        "ventricular dysfunction", "myocarditis", "toxic cardiomyopathy", "dilated cardiomyopathy",
        "congestive cardiomyopathy", "right ventricular failure", "biventricular dysfunction",
        "stress cardiomyopathy", "cardiac dysfunction", "diastolic dysfunction",
        "acute left ventricular failure", "chronic left ventricular failure",
    },
    "Hepatotox": {
        "hepatotoxicity", "drug-induced liver injury", "hepatic failure", "acute hepatic failure",
        "hepatitis", "liver injury", "cholestasis", "jaundice", "hyperbilirubinaemia",
        "hepatic cirrhosis", "portal hypertension", "venoocclusive liver disease",
        "nodular regenerative hyperplasia", "hepatic function abnormal", "transaminases increased",
        "alanine aminotransferase increased", "aspartate aminotransferase increased",
        "blood bilirubin increased", "gamma-glutamyltransferase increased",
        "hepatocellular injury", "mixed liver injury", "hepatic necrosis", "liver disorder",
        "hepatic enzyme increased", "liver function test increased", "liver function test abnormal",
        "cholestatic liver injury", "hepatitis acute", "hepatitis toxic", "hepatic steatosis",
        "hepatic encephalopathy", "subacute hepatic failure", "chronic hepatic failure",
    },
    "Neutropenia_Sepsis": {
        "neutropenia", "febrile neutropenia", "neutrophil count decreased", "agranulocytosis",
        "granulocytopenia", "neutropenic sepsis", "sepsis", "septic shock", "bacteraemia",
        "pancytopenia", "bone marrow failure", "myelosuppression", "leukopenia",
        "white blood cell count decreased", "neutropenic infection", "neutropenic colitis",
        "urosepsis", "escherichia sepsis", "klebsiella sepsis", "pseudomonal sepsis",
        "staphylococcal sepsis", "fungal sepsis", "bloodstream infection",
    },
    "Stomatitis_Ocular": {
        # Stomatitis / Mucositis
        "stomatitis", "mucosal inflammation", "aphthous ulcer", "mouth ulceration",
        "oral mucosal blistering", "oropharyngeal pain", "oral pain", "glossodynia",
        "oral mucosal erythema", "gingival ulceration", "lip ulceration", "cheilitis",
        "oral mucositis", "ulcerative stomatitis",
        # Ocular surface / Keratitis
        "dry eye", "keratitis", "punctate keratitis", "ulcerative keratitis",
        "corneal epithelial defect", "corneal erosion", "corneal opacity", "corneal ulcer",
        "corneal disorder", "keratopathy", "conjunctivitis", "blepharitis", "photophobia",
        "vision blurred", "visual acuity reduced", "lacrimation increased", "ocular hyperaemia",
        "eye irritation", "corneal toxicity", "meibomian gland dysfunction",
        "eye pain", "visual impairment", "eye pruritus", "corneal oedema",
        "conjunctival hyperaemia", "foreign body sensation in eyes", "ocular surface disease",
    },
}

SUB_AXES = {
    "Stomatitis_only": {
        "stomatitis", "mucosal inflammation", "aphthous ulcer", "mouth ulceration",
        "oral mucosal blistering", "oropharyngeal pain", "oral pain", "glossodynia",
        "oral mucosal erythema", "gingival ulceration", "lip ulceration", "cheilitis",
        "oral mucositis", "ulcerative stomatitis",
    },
    "Ocular_only": {
        "dry eye", "keratitis", "punctate keratitis", "ulcerative keratitis",
        "corneal epithelial defect", "corneal erosion", "corneal opacity", "corneal ulcer",
        "corneal disorder", "keratopathy", "conjunctivitis", "blepharitis", "photophobia",
        "vision blurred", "visual acuity reduced", "lacrimation increased", "ocular hyperaemia",
        "eye irritation", "corneal toxicity", "meibomian gland dysfunction",
        "eye pain", "visual impairment", "eye pruritus", "corneal oedema",
        "conjunctival hyperaemia", "foreign body sensation in eyes", "ocular surface disease",
    },
    "Diarrhoea_Colitis": {
        "diarrhoea", "colitis", "neutropenic colitis", "enterocolitis", "diarrhoea haemorrhagic",
        "frequent bowel movements", "gastroenteritis",
    },
    "Febrile_Neutropenia_Sepsis": {
        "febrile neutropenia", "neutropenic sepsis", "sepsis", "septic shock",
        "neutropenic infection", "neutropenic colitis", "bacteraemia", "urosepsis",
    },
    "ILD_no_RT": TOX_AXES["ILD"] - {"radiation pneumonitis"},
}

# 30 Pre-Specified Negative-Control MedDRA PTs (biologically unrelated to ADC target/payload mechanisms)
NEG_CONTROL_CANDIDATES = [
    "cataract", "toothache", "dental caries", "osteoarthritis", "cholelithiasis",
    "nephrolithiasis", "haemorrhoids", "varicose vein", "hernia", "inguinal hernia",
    "umbilical hernia", "hiatus hernia", "diverticulum", "diverticulitis", "tinnitus",
    "sciatica", "carpal tunnel syndrome", "intervertebral disc protrusion", "spinal osteoarthritis",
    "gout", "bursitis", "psoriasis", "eczema", "seborrhoeic keratosis", "lipoma",
    "uterine leiomyoma", "ingrowing nail", "glaucoma", "migraine", "vertigo",
    "benign prostatic hyperplasia", "hallux valgus", "trigger finger", "epistaxis",
    "sinusitis", "rhinitis", "allergic rhinitis", "otitis media", "ear pain",
    "dental abscess", "tooth fracture", "joint sprain", "tendonitis", "plantar fasciitis",
    "osteoarthritis", "gallbladder disorder", "renal cyst", "ovarian cyst", "breast cyst",
    "haemangioma", "varicose veins", "vitreous floaters", "presbyopia", "deafness",
    "hypoacusis", "epicondylitis", "meniscus injury", "rotator cuff syndrome",
    "gingivitis", "periodontitis",
]

# Country -> Region mapping
EU_CA_CODES = {
    "CA", "EU", "GB", "UK", "FR", "DE", "IT", "ES", "NL", "BE", "AT", "SE", "CH",
    "NO", "DK", "FI", "IE", "PT", "PL", "CZ", "GR", "HU", "RO", "BG", "HR", "SK",
    "SI", "LT", "LV", "EE", "LU", "CY", "MT", "IS",
}
EAST_ASIA_OTHER = {"CN", "KR", "TW", "HK", "SG"}

# FDA Approval dates (breast cancer) for Launch-Year-Matched Weber Effect window (first 24 months)
APPROVAL_DATES = {
    "T-DM1": (20130222, 20150222),
    "T-DXd": (20191220, 20211220),
    "SG": (20200422, 20220422),
    "Dato-DXd": (20250117, 20270117),
}


def drug_text(d: dict) -> str:
    return " ".join([str(d.get("name") or ""), str(d.get("sub") or ""), str(d.get("gen") or "")]).upper()


def match_drug_class(txt: str):
    # Check ADCs FIRST so trastuzumab deruxtecan / emtansine are never misclassified as plain trastuzumab!
    for adc in ("T-DXd", "T-DM1", "SG", "Dato-DXd"):
        if any(p in txt for p in DRUG_PATTERNS[adc]):
            return adc
    if any(p in txt for p in DRUG_PATTERNS["Eribulin"]):
        return "Eribulin"
    if any(p in txt for p in DRUG_PATTERNS["Trastuzumab_plain"]):
        return "Trastuzumab_plain"
    if any(p in txt for p in DRUG_PATTERNS["Taxane"]):
        return "Taxane"
    return None


def parse_ymd(s):
    if not s or len(str(s)) != 8 or not str(s).isdigit():
        return None
    try:
        return datetime.strptime(str(s), "%Y%m%d")
    except Exception:
        return None


def parse_date_int(s):
    if not s:
        return None
    s = str(s)
    if len(s) == 8 and s.isdigit():
        return int(s)
    if len(s) == 6 and s.isdigit():
        return int(s + "15")
    if len(s) == 4 and s.isdigit():
        return int(s + "0701")
    return None


# ---------------------------------------------------------------------------
# 2. Statistical Helpers (ROR, BCPNN IC025, Empirical Null, E-value, DL Meta)
# ---------------------------------------------------------------------------
def compute_2x2_ror_ic(a, b, c, d, sweeting=False):
    # a = exposed+event, b = exposed+no_event, c = unexp+event, d = unexp+no_event
    n = a + b + c + d
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(aa, bb, cc, dd) == 0:
        if sweeting and n > 0:
            # Sweeting et al. (2004) treatment-arm proportional continuity correction
            # eliminates unbalanced-arm zero-cell bias (crucial when n_e << n_u)
            ke = (a + b) / n
            ku = (c + d) / n
            aa += ke; bb += ke; cc += ku; dd += ku
        else:
            aa += 0.5; bb += 0.5; cc += 0.5; dd += 0.5
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = math.exp(math.log(ror) - 1.959964 * se)
    hi = math.exp(math.log(ror) + 1.959964 * se)
    z = math.log(ror) / se if se > 0 else 0.0
    pval = 2.0 * stats.norm.sf(abs(z))
    # Norén et al. (2013) Bayesian shrinkage IC & exact Gamma 2.5% credible bound (IC025)
    exp_cnt = ((a + b) * (a + c)) / n if n > 0 else 0.0
    ic = math.log2((a + 0.5) / (exp_cnt + 0.5)) if (exp_cnt + 0.5) > 0 else 0.0
    lam_lo = stats.gamma.ppf(0.025, a + 0.5, scale=1.0 / (exp_cnt + 0.5)) if (exp_cnt + 0.5) > 0 else 1e-9
    lam_hi = stats.gamma.ppf(0.975, a + 0.5, scale=1.0 / (exp_cnt + 0.5)) if (exp_cnt + 0.5) > 0 else 1e-9
    ic025 = math.log2(max(lam_lo, 1e-12))
    ic975 = math.log2(max(lam_hi, 1e-12))
    return {
        "a": int(a), "b": int(b), "c": int(c), "d": int(d),
        "ror": r_hu(ror, 2), "ror_lo": r_hu(lo, 2), "ror_hi": r_hu(hi, 2),
        "log_ror": math.log(ror), "se": se, "p": pval,
        "ic": r_hu(ic, 2), "ic025": r_hu(ic025, 2), "ic975": r_hu(ic975, 2),
    }


def compute_evalue(or_est, ci_lo, ci_hi, p_exp, p_unexp):
    """VanderWeele & Ding (2017) E-value using sqrt(OR) when arm prevalence >= 15%."""
    if or_est is None or ci_lo is None or ci_hi is None or or_est <= 0:
        return {"e_point": None, "e_ci": None, "formula": "NA"}
    common = max(p_exp, p_unexp) >= 0.15
    formula = "sqrt_OR_common_ge15pct" if common else "OR_rare_lt15pct"
    if or_est >= 1.0:
        rr = math.sqrt(or_est) if common else or_est
        rr_ci = (math.sqrt(ci_lo) if common else ci_lo) if ci_lo > 1.0 else 1.0
    else:
        inv_or = 1.0 / or_est
        rr = math.sqrt(inv_or) if common else inv_or
        rr_ci = (math.sqrt(1.0 / ci_hi) if common else (1.0 / ci_hi)) if ci_hi < 1.0 else 1.0
    e_pt = rr + math.sqrt(max(0.0, rr * (rr - 1.0)))
    e_ci = 1.0 if rr_ci <= 1.0 else rr_ci + math.sqrt(max(0.0, rr_ci * (rr_ci - 1.0)))
    return {"e_point": r_hu(e_pt, 2), "e_ci": r_hu(e_ci, 2), "formula": formula, "max_arm_prev_pct": r_hu(max(p_exp, p_unexp) * 100, 1)}


def fit_empirical_null(log_ests, ses):
    """Schuemie et al. (2014) exact marginal MLE for empirical null N(mu, sigma^2)."""
    y = np.asarray(log_ests, dtype=float)
    s2 = np.asarray(ses, dtype=float) ** 2
    valid = np.isfinite(y) & np.isfinite(s2) & (s2 > 0)
    y, s2 = y[valid], s2[valid]
    if len(y) < 5:
        return 0.0, 0.0
    def nll(params):
        mu, log_sig = params
        sig2 = math.exp(2.0 * log_sig)
        v = s2 + sig2
        return 0.5 * np.sum(np.log(2.0 * math.pi * v) + ((y - mu) ** 2) / v)
    res = minimize(nll, x0=[float(np.mean(y)), math.log(max(0.05, float(np.std(y))))], method="Nelder-Mead")
    mu_hat = float(res.x[0])
    sig_hat = math.exp(float(res.x[1]))
    if sig_hat < 1e-4:
        sig_hat = 0.0
    return mu_hat, sig_hat


def calibrate_p(log_est, se, mu_null, sig_null):
    if log_est is None or se is None or mu_null is None or sig_null is None:
        return None
    if not all(math.isfinite(float(x)) for x in (log_est, se, mu_null, sig_null)):
        return None
    denom = math.sqrt(se ** 2 + sig_null ** 2)
    if denom <= 0:
        return 1.0
    z_cal = (log_est - mu_null) / denom
    return float(2.0 * stats.norm.sf(abs(z_cal)))


def firth_logit(y, X, maxiter=80):
    """Firth bias-reduced logistic regression (Wald covariance from the final Fisher information)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(y) != X.shape[0] or len(y) <= X.shape[1] + 2:
        return None
    beta = np.zeros(X.shape[1], dtype=float)
    cov = None
    for _ in range(maxiter):
        eta = np.clip(X @ beta, -20.0, 20.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        xtw = X.T * w
        info = xtw @ X
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            return None
        h = np.sum((X @ cov) * (X * w[:, None]), axis=1)
        score = X.T @ (y - mu + h * (0.5 - mu))
        delta = cov @ score
        if not np.all(np.isfinite(delta)):
            return None
        beta = beta + delta
        if float(np.max(np.abs(delta))) < 1e-8:
            se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            if not np.all(np.isfinite(se)):
                return None
            return beta, se
    return None


def or_from_beta(beta, se):
    if beta is None or se is None or not (math.isfinite(beta) and math.isfinite(se) and 0 < se < 8):
        return None
    return {
        "beta": float(beta),
        "se": float(se),
        "or": r_hu(math.exp(beta), 2),
        "lo": r_hu(math.exp(beta - 1.959964 * se), 2),
        "hi": r_hu(math.exp(beta + 1.959964 * se), 2),
        "p": float(2.0 * stats.norm.sf(abs(beta / se))),
    }


def bootstrap_calibrated_p(beta, se, logs, ses, n_boot=400):
    """Plug-in calibrated P plus a null-resampled upper percentile that carries uncertainty in (mu, sigma)."""
    logs = np.asarray(logs, dtype=float)
    ses = np.asarray(ses, dtype=float)
    plug = calibrate_p(beta, se, *fit_empirical_null(logs, ses))
    if len(logs) < 5:
        return plug, None, None
    rng = np.random.default_rng(20261214)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(logs), len(logs))
        mu_b, sig_b = fit_empirical_null(logs[idx], ses[idx])
        pb = calibrate_p(beta, se, mu_b, sig_b)
        if pb is not None:
            draws.append(pb)
    if len(draws) < 50:
        return plug, None, None
    return plug, float(np.median(draws)), float(np.percentile(draws, 97.5))


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[order[i]] = val
        prev = val
    return np.clip(q, 0.0, 1.0).tolist()


def dl_meta_analysis(log_ors, ses):
    """DerSimonian-Laird random-effects meta-analysis."""
    y = np.asarray(log_ors, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k == 0:
        return None
    if k == 1:
        est = float(y[0]); se = math.sqrt(float(v[0]))
        return {"k": 1, "or": r_hu(math.exp(est), 2), "lo": r_hu(math.exp(est - 1.96 * se), 2), "hi": r_hu(math.exp(est + 1.96 * se), 2), "i2": 0.0, "q": 0.0, "p_het": 1.0, "p": float(2 * stats.norm.sf(abs(est / se)))}
    w = 1.0 / v
    y_fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - y_fe) ** 2))
    df = k - 1
    p_het = float(stats.chi2.sf(Q, df))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    y_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    i2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0
    z = y_re / se_re
    return {
        "k": int(k),
        "or": r_hu(math.exp(y_re), 2),
        "lo": r_hu(math.exp(y_re - 1.959964 * se_re), 2),
        "hi": r_hu(math.exp(y_re + 1.959964 * se_re), 2),
        "i2": r_hu(i2, 1),
        "q": r_hu(Q, 2),
        "p_het": float(p_het),
        "p": float(2.0 * stats.norm.sf(abs(z))),
        "tau2": r_hu(tau2, 4),
    }


def fit_logit_safe(df_sub, outcome_col, predictors):
    """Fit multivariable logistic regression cleanly, dropping constant/separated covariates."""
    y = df_sub[outcome_col].astype(float)
    if y.sum() < 3 or (len(y) - y.sum()) < 3:
        return None
    X_cols = []
    for i, col in enumerate(predictors):
        if df_sub[col].nunique() <= 1 or df_sub[col].std() <= 1e-8:
            continue
        # For adjustment covariates (after main exposure(s)), drop if quasi-complete separation (<2 events in level)
        if i >= 1 and col not in ("her2", "dxd", "her2_x_dxd", "expo", "is_jp", "jp_x_ild"):
            s1 = y[df_sub[col] == 1]
            s0 = y[df_sub[col] == 0]
            if len(s1) > 0 and (s1.sum() < 2 or (len(s1) - s1.sum()) < 2):
                continue
            if len(s0) > 0 and (s0.sum() < 2 or (len(s0) - s0.sum()) < 2):
                continue
        X_cols.append(col)
    if not X_cols:
        return None
    X = sm.add_constant(df_sub[X_cols].astype(float), has_constant="add")
    try:
        res = sm.Logit(y, X).fit(disp=False, maxiter=100)
        if res.mle_retvals.get("converged", False) and np.all(np.isfinite(res.bse)):
            return res
    except Exception:
        pass
    # Fallback: core predictors + age/hcp only
    core = [c for c in X_cols if c in ("expo", "her2", "dxd", "her2_x_dxd", "is_jp", "ax_ILD", "jp_x_ild", "age_ge65", "age_miss")]
    if core:
        try:
            res = sm.Logit(y, sm.add_constant(df_sub[core].astype(float), has_constant="add")).fit(disp=False, maxiter=100)
            if res.mle_retvals.get("converged", False) and np.all(np.isfinite(res.bse)):
                return res
        except Exception:
            pass
    # Minimal main-effect-only fallback
    main_only = [c for c in X_cols if c in ("expo", "her2", "dxd", "her2_x_dxd", "is_jp", "ax_ILD", "jp_x_ild")]
    if main_only:
        try:
            res = sm.Logit(y, sm.add_constant(df_sub[main_only].astype(float), has_constant="add")).fit(disp=False, maxiter=100)
            if res.mle_retvals.get("converged", False) and np.all(np.isfinite(res.bse)):
                return res
        except Exception:
            pass
    return None


def extract_term(res, term):
    if res is None or term not in res.params.index:
        return None
    b = float(res.params[term])
    se = float(res.bse[term])
    if not (math.isfinite(b) and math.isfinite(se) and se > 0 and se < 8.0):
        return None
    return {
        "beta": b, "se": se,
        "or": r_hu(math.exp(b), 2),
        "lo": r_hu(math.exp(b - 1.959964 * se), 2),
        "hi": r_hu(math.exp(b + 1.959964 * se), 2),
        "p": float(res.pvalues[term]),
    }


def fit_weibull_bootstrap(days_arr, n_boot=400):
    arr = np.asarray(days_arr, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 0) & (arr <= 1825)]
    n = len(arr)
    if n < 15:
        return None
    # Replace exact 0-day onset with 0.5 day for strictly positive Weibull MLE
    arr_pos = np.where(arr <= 0, 0.5, arr)
    beta, _, alpha = stats.weibull_min.fit(arr_pos, floc=0)
    betas, alphas = [], []
    for _ in range(n_boot):
        samp = np.random.choice(arr_pos, size=n, replace=True)
        try:
            b_i, _, a_i = stats.weibull_min.fit(samp, floc=0)
            if 0.05 < b_i < 20 and 0.1 < a_i < 10000:
                betas.append(b_i)
                alphas.append(a_i)
        except Exception:
            pass
    b_lo, b_hi = np.percentile(betas, [2.5, 97.5]) if len(betas) >= 50 else (beta, beta)
    a_lo, a_hi = np.percentile(alphas, [2.5, 97.5]) if len(alphas) >= 50 else (alpha, alpha)
    if b_hi < 1.0:
        profile = "Early failure"
    elif b_lo > 1.0:
        profile = "Wear-out failure"
    else:
        profile = "Random failure"
    return {
        "n": int(n),
        "median_days": r_hu(float(np.median(arr)), 1),
        "iqr_q25": r_hu(float(np.percentile(arr, 25)), 1),
        "iqr_q75": r_hu(float(np.percentile(arr, 75)), 1),
        "mean_days": r_hu(float(np.mean(arr)), 1),
        "beta": r_hu(float(beta), 2),
        "beta_lo": r_hu(float(b_lo), 2),
        "beta_hi": r_hu(float(b_hi), 2),
        "alpha": r_hu(float(alpha), 1),
        "alpha_lo": r_hu(float(a_lo), 1),
        "alpha_hi": r_hu(float(a_hi), 1),
        "profile": profile,
    }


def compute_smd(x_with, x_without, binary=False):
    x1 = np.asarray(x_with, dtype=float)
    x0 = np.asarray(x_without, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return None
    if binary:
        p1, p0 = np.mean(x1), np.mean(x0)
        denom = math.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2.0)
        return r_hu((p1 - p0) / denom, 3) if denom > 0 else 0.0
    m1, m0 = np.mean(x1), np.mean(x0)
    denom = math.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2.0)
    return r_hu((m1 - m0) / denom, 3) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# 3. Load, Deduplicate, Curate, and Build Analysis DataFrame
# ---------------------------------------------------------------------------
def load_and_curate():
    files = [
        "dato_dxd_all.json.gz",
        "sg_breast.json.gz",
        "t_dm1_breast.json.gz",
        "t_dxd_breast.json.gz",
        "eribulin_breast.json.gz",
        "trastuzumab_taxane_breast_contemporary.json.gz",
    ]
    raw_by_file = {}
    all_raw = []
    openfda_last_updated = None
    for fn in files:
        p = FULL_DIR / fn
        with gzip.open(p, "rt", encoding="utf-8") as f:
            obj = json.load(f)
        if not openfda_last_updated:
            openfda_last_updated = obj.get("openfda_last_updated")
        recs = obj["records"]
        raw_by_file[obj["label"]] = len(recs)
        for r in recs:
            r["_src"] = obj["label"]
            all_raw.append(r)

    n_total_pulled = len(all_raw)

    # Step 1: Exact deduplication by safetyreportid (keep highest safetyreportversion, then latest receiptdate)
    best_by_id = {}
    for r in all_raw:
        sid = str(r.get("id") or "")
        if not sid:
            continue
        ver = int(r["ver"]) if str(r.get("ver") or "").isdigit() else 0
        rcpt = int(r["rcpt"]) if str(r.get("rcpt") or "").isdigit() else 0
        rdate = int(r["rdate"]) if str(r.get("rdate") or "").isdigit() else 0
        key = (ver, rcpt, rdate)
        if sid not in best_by_id or key > best_by_id[sid][0]:
            best_by_id[sid] = (key, r)
    exact_dedup = [v[1] for v in best_by_id.values()]
    n_after_exact_dedup = len(exact_dedup)
    n_removed_exact_dup = n_total_pulled - n_after_exact_dedup

    # Step 2: Classify primary suspect, breast indication, medication errors, covariates
    flow = {
        "openfda_last_updated": openfda_last_updated,
        "raw_by_file": raw_by_file,
        "n_total_pulled": n_total_pulled,
        "n_removed_exact_dup": n_removed_exact_dup,
        "n_after_exact_dedup": n_after_exact_dedup,
        "n_removed_non_breast_ind": 0,
        "n_removed_no_target_ps": 0,
        "n_removed_multi_adc_ps": 0,
        "n_removed_mederr_only": 0,
        "n_removed_fuzzy_dup": 0,
        "dato_all_raw": raw_by_file.get("dato_dxd_all", 0),
        "dato_non_breast_excluded": 0,
    }

    rows = []
    for r in exact_dedup:
        drugs = r.get("drugs") or []
        ps_adcs = set()
        any_adcs = set()
        ps_eribulin = False
        ps_trast = False
        ps_taxane = False
        any_trast = False
        any_taxane = False
        breast_on_any = False
        breast_on_ps = False
        non_breast_on_ps = False

        concom = {k: 0 for k in CONCOM_PATTERNS}
        target_drug_objs = defaultdict(list)

        for d in drugs:
            txt = drug_text(d)
            ind = str(d.get("ind") or "")
            ch = str(d.get("char") or "")
            dcls = match_drug_class(txt)
            is_bc_ind = bool(BREAST_IND_RE.search(ind))
            is_non_bc_ind = bool(NON_BREAST_CANCER_RE.search(ind)) and not is_bc_ind
            if is_bc_ind:
                breast_on_any = True

            if dcls in ("T-DXd", "T-DM1", "SG", "Dato-DXd"):
                any_adcs.add(dcls)
                target_drug_objs[dcls].append(d)
                if ch == "1":
                    ps_adcs.add(dcls)
                    if is_bc_ind:
                        breast_on_ps = True
                    if is_non_bc_ind:
                        non_breast_on_ps = True
            elif dcls == "Eribulin":
                target_drug_objs["Eribulin"].append(d)
                if ch == "1":
                    ps_eribulin = True
                    if is_bc_ind:
                        breast_on_ps = True
                    if is_non_bc_ind:
                        non_breast_on_ps = True
            elif dcls == "Trastuzumab_plain":
                any_trast = True
                target_drug_objs["Trastuzumab_Taxane"].append(d)
                if ch == "1":
                    ps_trast = True
                    if is_bc_ind:
                        breast_on_ps = True
            elif dcls == "Taxane":
                any_taxane = True
                target_drug_objs["Trastuzumab_Taxane"].append(d)
                if ch == "1":
                    ps_taxane = True
                    if is_bc_ind:
                        breast_on_ps = True

            # Concomitant flags
            for ck, pats in CONCOM_PATTERNS.items():
                if ck == "radiation_ind":
                    if any(p in ind.upper() or p in txt for p in pats):
                        concom[ck] = 1
                elif ck == "her2_non_adc":
                    if dcls not in ("T-DXd", "T-DM1") and any(p in txt for p in pats):
                        concom[ck] = 1
                else:
                    if any(p in txt for p in pats):
                        concom[ck] = 1

        # Determine mutually exclusive exposure group
        if len(ps_adcs) > 1:
            flow["n_removed_multi_adc_ps"] += 1
            continue
        elif len(ps_adcs) == 1:
            exp_group = next(iter(ps_adcs))
        elif len(any_adcs) == 0 and ps_eribulin:
            exp_group = "Eribulin"
        elif len(any_adcs) == 0 and any_trast and any_taxane and (ps_trast or ps_taxane):
            exp_group = "Trastuzumab_Taxane"
        else:
            flow["n_removed_no_target_ps"] += 1
            continue

        # Explicit breast-cancer indication gate
        if not breast_on_any or (non_breast_on_ps and not breast_on_ps):
            flow["n_removed_non_breast_ind"] += 1
            if exp_group == "Dato-DXd":
                flow["dato_non_breast_excluded"] += 1
            continue

        # Parse reactions & MedDRA Medication-Error SMQ/HLT exclusion integrity_guard
        raw_rx = r.get("rx") or []
        all_pts = [str(x.get("pt") or "").strip().lower() for x in raw_rx if x.get("pt")]
        mederr_pts = [pt for pt in all_pts if MED_ERROR_RE.search(pt)]
        clin_pts = [pt for pt in all_pts if not MED_ERROR_RE.search(pt)]
        if len(clin_pts) == 0:
            flow["n_removed_mederr_only"] += 1
            continue
        clin_set = set(clin_pts)

        # Fatal outcome. Report-level death is any fatal flag. Reaction-linked death requires
        # outcome code 5 on a preferred term inside the organ set, so progression or an unrelated
        # fatal reaction in the same report is not counted as organ-specific fatality.
        has_prog = int(bool(clin_set & PROGRESSION_PT_SET) or any("metastases to" in pt for pt in clin_set))
        fatal_pts = set()
        for x in raw_rx:
            pt = str(x.get("pt") or "").strip().lower()
            if pt and str(x.get("out") or "") == "5" and not MED_ERROR_RE.search(pt):
                fatal_pts.add(pt)
        rx_fatal = len(fatal_pts) > 0
        is_death = int(str(r.get("death") or "") == "1" or rx_fatal)
        is_death_nonprog = int(is_death == 1 and has_prog == 0)

        # Country & Region (occurcountry primary, reportercountry fallback; track both!)
        oc = (r.get("oc") or "").strip().upper()
        rc = (r.get("rc") or "").strip().upper()
        country = oc if oc else (rc if rc else "UNK")
        if country == "JP":
            region = "JP"
        elif country == "US":
            region = "US"
        elif country in EU_CA_CODES:
            region = "EU_CA"
        elif country in EAST_ASIA_OTHER:
            region = "EastAsia_Other"
        elif country == "UNK":
            region = "UNK"
        else:
            region = "ROW"

        qual = str(r.get("qual") or "")
        is_hcp = int(qual in ("1", "2", "3"))
        is_serious = int(str(r.get("ser") or "") == "1")
        sex = str(r.get("sex") or "")
        sex_f = 1 if sex == "2" else (0 if sex == "1" else np.nan)
        age = r.get("age")
        wt = r.get("wt")
        rdate_int = parse_date_int(r.get("rdate"))
        ryear = int(str(rdate_int)[:4]) if rdate_int else None

        # Time-to-event extraction from target exposure drug entries:
        # Use EARLIEST start date and LATEST end date across all cycles of the target drug
        # (eliminates 0-day/1-day single-infusion FAERS cycle entry artifact!)
        rdate_dt = parse_ymd(r.get("rdate"))
        starts_dt, ends_dt, durs_ge2 = [], [], []
        for td in target_drug_objs[exp_group]:
            if str(td.get("char") or "") != "1" and exp_group != "Trastuzumab_Taxane":
                continue
            sdt = parse_ymd(td.get("start"))
            edt = parse_ymd(td.get("end"))
            dur = td.get("dur_days")
            if sdt is not None:
                starts_dt.append(sdt)
            if edt is not None:
                ends_dt.append(edt)
            if dur is not None and 2.0 <= dur <= 1825.0:
                durs_ge2.append(float(dur))
        start_present = int(len(starts_dt) > 0)
        ttd_days = None
        if starts_dt and ends_dt:
            span = (max(ends_dt) - min(starts_dt)).days
            if 1 <= span <= 1825:
                ttd_days = float(span)
        if ttd_days is None and durs_ge2:
            ttd_days = max(durs_ge2)
        itr_days = None
        if starts_dt and rdate_dt is not None:
            diff_r = (rdate_dt - min(starts_dt)).days
            if 1 <= diff_r <= 1825:
                itr_days = float(diff_r)

        # Launch-matched window indicator (first 24 post-approval months)
        in_launch24 = 0
        if exp_group in APPROVAL_DATES and rdate_int:
            lo_d, hi_d = APPROVAL_DATES[exp_group]
            in_launch24 = int(lo_d <= rdate_int <= hi_d)

        # Target & Payload indicators for 2x2 factorial
        is_adc = int(exp_group in ("T-DXd", "T-DM1", "SG", "Dato-DXd"))
        target_her2 = int(exp_group in ("T-DXd", "T-DM1")) if is_adc else np.nan
        payload_dxd = int(exp_group in ("T-DXd", "Dato-DXd")) if is_adc else np.nan

        row = {
            "id": str(r.get("id")),
            "exp": exp_group,
            "is_adc": is_adc,
            "her2": target_her2,
            "dxd": payload_dxd,
            "rdate": rdate_int,
            "ryear": ryear,
            "in_launch24": in_launch24,
            "age": age if age is not None else np.nan,
            "sex": sex if sex in ("1", "2") else "UNK",
            "sex_male": int(sex == "1"),
            "sex_female": int(sex == "2"),
            "wt": wt if wt is not None else np.nan,
            "oc": oc if oc else "UNK",
            "country": country,
            "region": region,
            "hcp": is_hcp,
            "serious": is_serious,
            "death": is_death,
            "death_nonprog": is_death_nonprog,
            "hosp": int(str(r.get("hosp") or "") == "1"),
            "lt": int(str(r.get("lt") or "") == "1"),
            "has_prog": has_prog,
            "has_any_mederr": int(len(mederr_pts) > 0),
            "breast_on_ps": int(breast_on_ps),
            "co_adc_concom": int(len(any_adcs) > 1),
            "n_drugs": len(drugs),
            "polypharm_ge5": int(len(drugs) >= 5),
            "concom_anthra": concom["anthracycline"],
            "concom_ici": concom["ici"],
            "concom_cdk46i": concom["cdk46i"],
            "concom_her2_mab": concom["her2_non_adc"],
            "concom_rt": concom["radiation_ind"],
            "concom_steroid": concom["steroid"],
            "concom_gcsf": concom["gcsf"],
            "start_present": start_present,
            "ttd_days": ttd_days if ttd_days is not None else np.nan,
            "itr_days": itr_days if itr_days is not None else np.nan,
            "top3_pts": "|".join(sorted(clin_set)[:3]),
            "_pts": clin_set,
        }
        for ax, pset in TOX_AXES.items():
            row[f"ax_{ax}"] = int(bool(clin_set & pset))
            row[f"death_pt_{ax}"] = int(bool(fatal_pts & pset))
        for sax, pset in SUB_AXES.items():
            row[f"sub_{sax}"] = int(bool(clin_set & pset))
        row["death_pt_ILD_no_RT"] = int(bool(fatal_pts & SUB_AXES["ILD_no_RT"]))
        rows.append(row)

    df = pd.DataFrame(rows)

    # Step 3: Fuzzy demographic deduplication (complete sex + rounded age + country + rdate + exp + top3_pts)
    has_demo = (df["sex"] != "UNK") & df["age"].notna() & (df["country"] != "UNK") & df["rdate"].notna()
    df["_fuzzy_key"] = np.where(
        has_demo,
        df["exp"] + "|" + df["sex"] + "|" + df["age"].fillna(-1).round(0).astype(int).astype(str) + "|" + df["country"] + "|" + df["rdate"].fillna(0).astype(int).astype(str) + "|" + df["top3_pts"],
        "UNIQUE_" + df["id"],
    )
    # Sort so richer records (with TTD date & more drugs) are kept first
    df = df.sort_values(by=["ttd_days", "n_drugs", "id"], ascending=[True, False, False], na_position="last")
    before_fuzzy = len(df)
    df = df.drop_duplicates(subset=["_fuzzy_key"], keep="first").reset_index(drop=True)
    flow["n_removed_fuzzy_dup"] = int(before_fuzzy - len(df))
    flow["n_final_analytic"] = int(len(df))
    flow["n_final_by_exp"] = {k: int(v) for k, v in df["exp"].value_counts().items()}
    flow["n_final_4adcs"] = int(df["is_adc"].sum())
    flow["n_final_non_adc"] = int((df["is_adc"] == 0).sum())

    # Derived modeling covariates
    df["age_ge65"] = (df["age"] >= 65).astype(int)
    df["age_lt50"] = (df["age"] < 50).astype(int)
    df["age_miss"] = df["age"].isna().astype(int)
    df["reg_jp"] = (df["region"] == "JP").astype(int)
    df["reg_euca"] = (df["region"] == "EU_CA").astype(int)
    df["reg_other"] = (~df["region"].isin(["US", "JP", "EU_CA"])).astype(int)
    df["era_ge2023"] = (df["ryear"].fillna(2020) >= 2023).astype(int)
    df["no_highrisk_concom"] = ((df["concom_anthra"] == 0) & (df["concom_ici"] == 0) & (df["concom_rt"] == 0) & (df["co_adc_concom"] == 0)).astype(int)

    return df, flow


# ---------------------------------------------------------------------------
# 4. External ClinicalTrials.gov v2 & FDA USPI Calibration Parser
# ---------------------------------------------------------------------------
def parse_rct_and_uspi():
    ct = json.loads((VAL_DIR / "ctgov_pivotal_breast_adc_rcts.json").read_text())
    # Map trial arms explicitly to ADC
    trial_arm_map = {
        "DESTINY-Breast01": [("T-DXd", ["Part 2a", "Part 1: DS-8201a Low Dose"])],  # approved 5.4 mg/kg dose!
        "DESTINY-Breast02": [("T-DXd", ["Trastuzumab Deruxtecan"])],
        "DESTINY-Breast03": [("T-DXd", ["Trastuzumab Deruxtecan"]), ("T-DM1", ["Ado-trastuzumab Emtansine"])],
        "DESTINY-Breast04": [("T-DXd", ["Trastuzumab Deruxtecan"])],
        "DESTINY-Breast06": [("T-DXd", ["T-DXd"])],
        "EMILIA": [("T-DM1", ["Trastuzumab Emtansine"])],  # exact arm EG000 only (not crossover EG002)
        "KATHERINE": [("T-DM1", ["Trastuzumab Emtansine"])],
        "TH3RESA": [("T-DM1", ["Trastuzumab Emtansine"])],  # exact arm EG000 only (not Post TPC switch)
        "ASCENT": [("SG", ["Sacituzumab Govitecan"])],
        "TROPiCS-02": [("SG", ["Sacituzumab Govitecan"])],
        "TROPION-Breast01": [("Dato-DXd", ["Dato-DXd"])],
    }

    per_trial_rows = []
    pooled = {d: {"n_at_risk": 0, "sae_total": 0, "deaths_n": 0, "deaths_denom": 0, "axes_sae": defaultdict(int), "axes_sae_maxpt": defaultdict(int), "axes_any": defaultdict(int)} for d in ("T-DXd", "T-DM1", "SG", "Dato-DXd")}

    for tname, td in ct["trials"].items():
        groups = {g["id"]: g for g in td["eventGroups"]}
        for adc, match_strs in trial_arm_map[tname]:
            matched_gids = []
            for gid, g in groups.items():
                title = g.get("title") or ""
                if tname == "EMILIA" and gid != "EG000":
                    continue
                if tname == "TH3RESA" and gid != "EG000":
                    continue
                if any(ms.lower() in title.lower() for ms in match_strs):
                    matched_gids.append(gid)
            n_risk = sum(int(groups[g].get("seriousNumAtRisk") or 0) for g in matched_gids)
            sae_tot = sum(int(groups[g].get("seriousNumAffected") or 0) for g in matched_gids)
            d_aff = sum(int(groups[g].get("deathsNumAffected") or 0) for g in matched_gids if groups[g].get("deathsNumAffected") is not None)
            d_risk = sum(int(groups[g].get("deathsNumAtRisk") or 0) for g in matched_gids if groups[g].get("deathsNumAffected") is not None)

            pooled[adc]["n_at_risk"] += n_risk
            pooled[adc]["sae_total"] += sae_tot
            pooled[adc]["deaths_n"] += d_aff
            pooled[adc]["deaths_denom"] += d_risk

            # For each organ axis, take the MAX single-PT incidence in seriousEvents (conservative non-double-counted lower bound)
            # AND sum of distinct SAE events (upper bound), tracking both clearly!
            ax_sae_max = {}
            ax_any_max = {}
            for ax, pset in TOX_AXES.items():
                best_sae = 0
                sum_sae = 0
                best_any = 0
                for ev in td.get("seriousEvents", []):
                    term = (ev.get("term") or "").strip().lower()
                    if term in pset:
                        cnt = sum(int(st.get("numAffected") or 0) for st in ev.get("stats", []) if st.get("groupId") in matched_gids)
                        best_sae = max(best_sae, cnt)
                        sum_sae += cnt
                for ev in td.get("seriousEvents", []) + td.get("otherEvents", []):
                    term = (ev.get("term") or "").strip().lower()
                    if term in pset:
                        cnt = sum(int(st.get("numAffected") or 0) for st in ev.get("stats", []) if st.get("groupId") in matched_gids)
                        best_any = max(best_any, cnt)
                # Cap summed SAE at n_risk; use sum_sae for ILD/Cardio (rare non-overlapping PTs) and best_any for OAE
                ax_sae_max[ax] = min(n_risk, sum_sae)
                ax_any_max[ax] = min(n_risk, max(sum_sae, best_any))
                pooled[adc]["axes_sae"][ax] += ax_sae_max[ax]
                pooled[adc]["axes_sae_maxpt"][ax] += int(best_sae)
                pooled[adc]["axes_any"][ax] += ax_any_max[ax]

            per_trial_rows.append({
                "trial": tname, "nct": td["nct"], "adc": adc,
                "n_at_risk": n_risk, "sae_total": sae_tot,
                "sae_pct": r_hu(100.0 * sae_tot / n_risk, 1) if n_risk else None,
                "deaths_n": d_aff if d_risk else None,
                "deaths_denom": d_risk if d_risk else None,
                "ild_sae_n": ax_sae_max["ILD"],
                "ild_sae_pct": r_hu(100.0 * ax_sae_max["ILD"] / n_risk, 2) if n_risk else None,
                "card_sae_n": ax_sae_max["Cardiotox"],
                "card_sae_pct": r_hu(100.0 * ax_sae_max["Cardiotox"] / n_risk, 2) if n_risk else None,
                "hep_sae_n": ax_sae_max["Hepatotox"],
                "hep_sae_pct": r_hu(100.0 * ax_sae_max["Hepatotox"] / n_risk, 2) if n_risk else None,
                "neut_sae_n": ax_sae_max["Neutropenia_Sepsis"],
                "neut_sae_pct": r_hu(100.0 * ax_sae_max["Neutropenia_Sepsis"] / n_risk, 2) if n_risk else None,
                "stom_oc_any_n": ax_any_max["Stomatitis_Ocular"],
                "stom_oc_any_pct": r_hu(100.0 * ax_any_max["Stomatitis_Ocular"] / n_risk, 2) if n_risk else None,
            })

    pooled_summary = {}
    for adc, d in pooled.items():
        n = d["n_at_risk"]
        pooled_summary[adc] = {
            "n_at_risk": n,
            "sae_total": d["sae_total"],
            "sae_pct": r_hu(100.0 * d["sae_total"] / n, 1) if n else None,
            "axes_sae_pct": {ax: r_hu(100.0 * d["axes_sae"][ax] / n, 2) for ax in TOX_AXES},
            "axes_sae_maxpt_pct": {ax: r_hu(100.0 * d["axes_sae_maxpt"][ax] / n, 2) for ax in TOX_AXES},
            "axes_any_pct": {ax: r_hu(100.0 * d["axes_any"][ax] / n, 2) for ax in TOX_AXES},
            "axes_sae_n": {ax: int(d["axes_sae"][ax]) for ax in TOX_AXES},
            "axes_sae_maxpt_n": {ax: int(d["axes_sae_maxpt"][ax]) for ax in TOX_AXES},
            "axes_any_n": {ax: int(d["axes_any"][ax]) for ax in TOX_AXES},
        }

    def _gids(td, needles):
        out = []
        for g in td["eventGroups"]:
            title = g.get("title") or ""
            if any(nd.lower() in title.lower() for nd in needles):
                out.append(g["id"])
        return out

    def _risk(td, gids):
        groups = {g["id"]: g for g in td["eventGroups"]}
        return sum(int(groups[g].get("seriousNumAtRisk") or 0) for g in gids if g in groups)

    def _bounds(td, gids, pset):
        best, best_term, total = 0, None, 0
        for ev in td.get("seriousEvents", []):
            term = (ev.get("term") or "").strip().lower()
            if term not in pset:
                continue
            cnt = sum(int(st.get("numAffected") or 0) for st in ev.get("stats", []) if st.get("groupId") in gids)
            total += cnt
            if cnt >= best:
                best, best_term = cnt, term
        return best, best_term, total

    def _term_n(td, gids, term):
        if not term:
            return 0
        for ev in td.get("seriousEvents", []):
            if (ev.get("term") or "").strip().lower() == term:
                return sum(int(st.get("numAffected") or 0) for st in ev.get("stats", []) if st.get("groupId") in gids)
        return 0

    db = ct["trials"]["DESTINY-Breast03"]
    g_dxd = _gids(db, ["Trastuzumab Deruxtecan"])
    g_dm1 = _gids(db, ["Ado-trastuzumab Emtansine"])
    n_dxd, n_dm1 = _risk(db, g_dxd), _risk(db, g_dm1)
    db03_axes = {}
    for ax in ("ILD", "Cardiotox"):
        b1, t1, s1 = _bounds(db, g_dxd, TOX_AXES[ax])
        b0, t0, s0 = _bounds(db, g_dm1, TOX_AXES[ax])
        a_same, c_same = _term_n(db, g_dxd, t1), _term_n(db, g_dm1, t1)
        same = compute_2x2_ror_ic(a_same, max(n_dxd - a_same, 0), c_same, max(n_dm1 - c_same, 0))
        db03_axes[ax] = {
            "n_tdxd": int(n_dxd), "n_tdm1": int(n_dm1),
            "max_pt_tdxd": int(b1), "max_pt_term_tdxd": t1,
            "max_pt_tdm1": int(b0), "max_pt_term_tdm1": t0,
            "sum_pt_tdxd": int(s1), "sum_pt_tdm1": int(s0),
            "same_pt": t1,
            "same_pt_tdxd": int(a_same), "same_pt_tdm1": int(c_same),
            "same_pt_ror": same["ror"], "same_pt_lo": same["ror_lo"], "same_pt_hi": same["ror_hi"], "same_pt_p": same["p"],
        }
    def _term_n_pool(td, gids, term, pool="seriousEvents"):
        if not term:
            return 0
        for ev in td.get(pool, []):
            if (ev.get("term") or "").strip().lower() == term:
                return sum(int(st.get("numAffected") or 0) for st in ev.get("stats", []) if st.get("groupId") in gids)
        return 0

    def _single_pt_contrast(tname, g1_id, g0_id, term, pool="seriousEvents"):
        td = ct["trials"][tname]
        n1, n0 = _risk(td, [g1_id]), _risk(td, [g0_id])
        c1 = _term_n_pool(td, [g1_id], term, pool)
        c0 = _term_n_pool(td, [g0_id], term, pool)
        res = compute_2x2_ror_ic(c1, max(n1 - c1, 0), c0, max(n0 - c0, 0))
        return {
            "nct": td.get("nct"), "term": term, "pool": pool,
            "n1": int(n1), "c1": int(c1), "pct1": r_hu(100.0 * c1 / n1, 1) if n1 else None,
            "n0": int(n0), "c0": int(c0), "pct0": r_hu(100.0 * c0 / n0, 1) if n0 else None,
            "or": res["ror"], "lo": res["ror_lo"], "hi": res["ror_hi"], "p": res["p"],
        }

    within_trial = {
        "DESTINY-Breast03": {
            "nct": db.get("nct"),
            "contrast": "T-DXd versus T-DM1, randomised within trial",
            "axes": db03_axes,
            "other_events": {
                "pneumonitis": _single_pt_contrast("DESTINY-Breast03", "EG000", "EG001", "pneumonitis", "otherEvents"),
                "ast_increased": _single_pt_contrast("DESTINY-Breast03", "EG000", "EG001", "aspartate aminotransferase increased", "otherEvents"),
                "alt_increased": _single_pt_contrast("DESTINY-Breast03", "EG000", "EG001", "alanine aminotransferase increased", "otherEvents"),
            },
        },
        "TROPION-Breast01": {
            "nct": ct["trials"]["TROPION-Breast01"].get("nct"),
            "contrast": "Dato-DXd versus investigator's choice chemotherapy",
            "stomatitis_other": _single_pt_contrast("TROPION-Breast01", "EG000", "EG001", "stomatitis", "otherEvents"),
            "dry_eye_other": _single_pt_contrast("TROPION-Breast01", "EG000", "EG001", "dry eye", "otherEvents"),
            "keratitis_other": _single_pt_contrast("TROPION-Breast01", "EG000", "EG001", "keratitis", "otherEvents"),
        },
        "DESTINY-Breast04": {
            "nct": ct["trials"]["DESTINY-Breast04"].get("nct"),
            "contrast": "T-DXd versus physician's choice chemotherapy",
            "ild_serious": _single_pt_contrast("DESTINY-Breast04", "EG000", "EG001", "interstitial lung disease", "seriousEvents"),
        },
        "DESTINY-Breast06": {
            "nct": ct["trials"]["DESTINY-Breast06"].get("nct"),
            "contrast": "T-DXd versus chemotherapy",
            "ild_serious": _single_pt_contrast("DESTINY-Breast06", "EG000", "EG001", "interstitial lung disease", "seriousEvents"),
        },
        "ASCENT": {
            "nct": ct["trials"]["ASCENT"].get("nct"),
            "contrast": "SG versus treatment of physician's choice",
            "febrile_neutropenia_serious": _single_pt_contrast("ASCENT", "EG000", "EG001", "febrile neutropenia", "seriousEvents"),
            "diarrhoea_serious": _single_pt_contrast("ASCENT", "EG000", "EG001", "diarrhoea", "seriousEvents"),
        },
        "TROPiCS-02": {
            "nct": ct["trials"]["TROPiCS-02"].get("nct"),
            "contrast": "SG versus treatment of physician's choice",
            "febrile_neutropenia_serious": _single_pt_contrast("TROPiCS-02", "EG000", "EG001", "febrile neutropenia", "seriousEvents"),
            "diarrhoea_serious": _single_pt_contrast("TROPiCS-02", "EG000", "EG001", "diarrhoea", "seriousEvents"),
        },
        "KATHERINE": {
            "nct": ct["trials"]["KATHERINE"].get("nct"),
            "contrast": "T-DM1 versus trastuzumab",
            "ast_increased_other": _single_pt_contrast("KATHERINE", "EG001", "EG000", "aspartate aminotransferase increased", "otherEvents"),
            "alt_increased_other": _single_pt_contrast("KATHERINE", "EG001", "EG000", "alanine aminotransferase increased", "otherEvents"),
        },
    }

    # Parse exact official FDA USPI safety benchmarks directly from downloaded JSON text
    uspi_raw = json.loads((VAL_DIR / "fda_uspi_breast_adc_labels.json").read_text())
    uspi_meta = {}
    for drug, lb in uspi_raw["labels"].items():
        wp = " ".join(lb.get("warnings_and_cautions") or [])
        bw = " ".join(lb.get("boxed_warning") or [])
        ar = " ".join(lb.get("adverse_reactions") or [])
        tto_matches = re.findall(r"median time to [^.\n]{5,120}\.", wp + " " + ar, re.I)
        uspi_meta[drug] = {
            "brand": lb["brand"],
            "effective_time": lb["effective_time"],
            "application_number": lb["application_number"],
            "has_boxed_warning": bool(bw.strip()),
            "boxed_warning_excerpt": bw[:300].strip(),
            "median_tto_excerpts": tto_matches[:8],
        }
    return {"per_trial": per_trial_rows, "pooled_by_adc": pooled_summary, "uspi_meta": uspi_meta, "within_trial": within_trial}


# ---------------------------------------------------------------------------
# 5. Main Analysis Pipeline
# ---------------------------------------------------------------------------
def main():
    print("[1/9] Loading, deduplicating, and curating full openFDA FAERS cohorts...", flush=True)
    df, flow = load_and_curate()
    print(f"  Final analytic cohort N={len(df)} | 4 ADCs={flow['n_final_4adcs']} | Non-ADC={flow['n_final_non_adc']}", flush=True)
    print("  By exposure:", flow["n_final_by_exp"], flush=True)

    adcs = ["T-DXd", "Dato-DXd", "SG", "T-DM1"]
    all_groups = ["T-DXd", "Dato-DXd", "SG", "T-DM1", "Eribulin", "Trastuzumab_Taxane"]
    axes_list = ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_Ocular", "Fatal_All", "Fatal_NonProg"]

    def get_outcome_col(ax):
        if ax == "Fatal_All":
            return "death"
        if ax == "Fatal_NonProg":
            return "death_nonprog"
        return f"ax_{ax}"

    # -----------------------------------------------------------------------
    # Baseline Table 1 Summary
    # -----------------------------------------------------------------------
    print("[2/9] Computing Table 1 baseline demographics, regions, and organ counts...", flush=True)
    table1 = {}
    for grp in all_groups:
        sub = df[df["exp"] == grp]
        n = len(sub)
        age_ok = sub["age"].dropna()
        table1[grp] = {
            "n": int(n),
            "age_n": int(len(age_ok)),
            "age_miss_pct": r_hu(100.0 * sub["age"].isna().mean(), 1),
            "age_median": r_hu(float(age_ok.median()), 1) if len(age_ok) else None,
            "age_q25": r_hu(float(age_ok.quantile(0.25)), 1) if len(age_ok) else None,
            "age_q75": r_hu(float(age_ok.quantile(0.75)), 1) if len(age_ok) else None,
            "female_n": int(sub["sex_female"].sum()),
            "female_pct": r_hu(100.0 * sub["sex_female"].mean(), 1),
            "male_n": int(sub["sex_male"].sum()),
            "sex_miss_pct": r_hu(100.0 * (sub["sex"] == "UNK").mean(), 1),
            "hcp_n": int(sub["hcp"].sum()),
            "hcp_pct": r_hu(100.0 * sub["hcp"].mean(), 1),
            "serious_n": int(sub["serious"].sum()),
            "serious_pct": r_hu(100.0 * sub["serious"].mean(), 1),
            "death_n": int(sub["death"].sum()),
            "death_pct": r_hu(100.0 * sub["death"].mean(), 1),
            "death_nonprog_n": int(sub["death_nonprog"].sum()),
            "death_nonprog_pct": r_hu(100.0 * sub["death_nonprog"].mean(), 1),
            "reg_US_n": int((sub["region"] == "US").sum()),
            "reg_US_pct": r_hu(100.0 * (sub["region"] == "US").mean(), 1),
            "reg_JP_n": int((sub["region"] == "JP").sum()),
            "reg_JP_pct": r_hu(100.0 * (sub["region"] == "JP").mean(), 1),
            "reg_EU_CA_n": int((sub["region"] == "EU_CA").sum()),
            "reg_EU_CA_pct": r_hu(100.0 * (sub["region"] == "EU_CA").mean(), 1),
            "reg_Other_n": int((~sub["region"].isin(["US", "JP", "EU_CA"])).sum()),
            "reg_Other_pct": r_hu(100.0 * (~sub["region"].isin(["US", "JP", "EU_CA"])).mean(), 1),
            "concom_anthra_pct": r_hu(100.0 * sub["concom_anthra"].mean(), 1),
            "concom_ici_pct": r_hu(100.0 * sub["concom_ici"].mean(), 1),
            "concom_rt_pct": r_hu(100.0 * sub["concom_rt"].mean(), 1),
            "polypharm_ge5_pct": r_hu(100.0 * sub["polypharm_ge5"].mean(), 1),
            "launch24_n": int(sub["in_launch24"].sum()),
            "axes_n": {ax: int(sub[get_outcome_col(ax)].sum()) for ax in axes_list},
            "axes_pct": {ax: r_hu(100.0 * sub[get_outcome_col(ax)].mean(), 2) for ax in axes_list},
            "sub_axes_n": {sax: int(sub[f"sub_{sax}"].sum()) for sax in SUB_AXES},
            "sub_axes_pct": {sax: r_hu(100.0 * sub[f"sub_{sax}"].mean(), 2) for sax in SUB_AXES},
        }

    # -----------------------------------------------------------------------
    # 30 Negative-Control PTs & Empirical Null Calibration
    # -----------------------------------------------------------------------
    print("[3/9] Selecting 30 observed negative-control PTs & fitting Empirical Null (Schuemie MLE)...", flush=True)
    pt_counter = Counter()
    for pset in df["_pts"]:
        pt_counter.update(pset)
    # Keep distinct candidates with >= 5 total occurrences across cohort (so empirical null is truly data-driven!)
    seen_nc = set()
    nc_scored = []
    for pt in NEG_CONTROL_CANDIDATES:
        if pt not in seen_nc and pt_counter[pt] >= 3:
            seen_nc.add(pt)
            nc_scored.append((pt, pt_counter[pt]))
    nc_scored.sort(key=lambda x: -x[1])
    neg_controls_30 = [pt for pt, _ in nc_scored[:30]]
    # If fewer than 30 have >=3, backfill with >=1 from remaining candidates
    if len(neg_controls_30) < 30:
        for pt in NEG_CONTROL_CANDIDATES:
            if pt not in seen_nc and pt_counter[pt] >= 1:
                seen_nc.add(pt)
                neg_controls_30.append(pt)
            if len(neg_controls_30) == 30:
                break
    print(f"  Verified {len(neg_controls_30)} negative-control PTs (counts range {min(pt_counter[p] for p in neg_controls_30)}..{max(pt_counter[p] for p in neg_controls_30)})", flush=True)

    # Identically adjusted negative controls: the same covariate set as the primary aROR.
    # A control is informative only when both arms have at least one event and the adjusted
    # log-odds ratio is finite. Fewer than five informative controls leaves sigma unidentified.
    df_nonadc = df[df["is_adc"] == 0]
    df_4adc = df[df["is_adc"] == 1].copy()
    covars = ["age_ge65", "age_lt50", "age_miss", "sex_male", "reg_jp", "reg_euca", "reg_other", "hcp", "concom_anthra", "concom_ici", "concom_rt", "polypharm_ge5", "era_ge2023"]
    for i, pt in enumerate(neg_controls_30):
        df[f"_nc{i}"] = [int(pt in s) for s in df["_pts"]]
    emp_null_vs_nonadc = {}
    neg_control_details = {}
    for adc in adcs:
        sub = df[(df["exp"] == adc) | (df["is_adc"] == 0)].copy()
        sub["expo"] = (sub["exp"] == adc).astype(int)
        logs, ses, rows_nc = [], [], []
        for i, pt in enumerate(neg_controls_30):
            col = f"_nc{i}"
            a = int(sub.loc[sub["expo"] == 1, col].sum())
            c = int(sub.loc[sub["expo"] == 0, col].sum())
            n_e = int((sub["expo"] == 1).sum())
            n_u = int((sub["expo"] == 0).sum())
            crude = compute_2x2_ror_ic(a, n_e - a, c, n_u - c, sweeting=True)
            adj = extract_term(fit_logit_safe(sub, col, ["expo"] + covars), "expo") if a >= 1 and c >= 1 else None
            informative = bool(adj is not None and adj["se"] < 1.5)
            if informative:
                logs.append(float(adj["beta"]))
                ses.append(float(adj["se"]))
            rows_nc.append({
                "pt": pt, "a": a, "c": c,
                "ror": adj["or"] if informative else crude["ror"],
                "log_ror": r_hu(adj["beta"] if informative else crude["log_ror"], 3),
                "se": r_hu(adj["se"] if informative else crude["se"], 3),
                "informative_adjusted": informative,
                "estimator": "adjusted_logit" if informative else "not_used_in_null",
            })
        n_inf = len(logs)
        if n_inf >= 5:
            mu_n, sig_n = fit_empirical_null(logs, ses)
            identifiable = True
        else:
            mu_n, sig_n = None, None
            identifiable = False
        emp_null_vs_nonadc[adc] = {
            "identifiable": identifiable,
            "mu": r_hu(mu_n, 3) if mu_n is not None else None,
            "sigma": r_hu(sig_n, 3) if sig_n is not None else None,
            "mu_raw": mu_n,
            "sigma_raw": sig_n,
            "n_nc": len(neg_controls_30),
            "n_nonzero_pairs": n_inf,
            "n_informative_adjusted": n_inf,
            "logs": logs,
            "ses": ses,
        }
        neg_control_details[adc] = rows_nc
        tag = f"mu={mu_n:.3f}, sigma={sig_n:.3f}" if identifiable else "not identifiable"
        print(f"  Adjusted empirical null [{adc}]: {tag} (informative={n_inf}/30)", flush=True)

    shared_logs, shared_ses = [], []
    for adc in adcs:
        if emp_null_vs_nonadc[adc]["identifiable"]:
            shared_logs.extend(emp_null_vs_nonadc[adc]["logs"])
            shared_ses.extend(emp_null_vs_nonadc[adc]["ses"])
    if len(shared_logs) >= 5:
        sh_mu, sh_sig = fit_empirical_null(shared_logs, shared_ses)
    else:
        sh_mu, sh_sig = None, None
    shared_empirical_null = {
        "mu": r_hu(sh_mu, 3) if sh_mu is not None else None,
        "sigma": r_hu(sh_sig, 3) if sh_sig is not None else None,
        "mu_raw": sh_mu,
        "sigma_raw": sh_sig,
        "n_controls": len(shared_logs),
        "source": "identically adjusted negative controls from drugs with at least five informative controls",
    }
    print(f"  Shared null: mu={sh_mu}, sigma={sh_sig}, n={len(shared_logs)}", flush=True)

    # -----------------------------------------------------------------------
    # Primary Active-Comparator Disproportionality & Multivariable aROR (4 ADCs vs Non-ADC)
    # -----------------------------------------------------------------------
    print("[4/9] Fitting Primary Active-Comparator aROR, IC025, q_cal & E-values...", flush=True)

    primary_vs_nonadc = {}
    primary_vs_eribulin = {}
    primary_vs_trast_tax = {}
    all_cal_pvals = []
    cal_keys = []

    for adc in adcs:
        primary_vs_nonadc[adc] = {}
        primary_vs_eribulin[adc] = {}
        primary_vs_trast_tax[adc] = {}
        identifiable = emp_null_vs_nonadc[adc]["identifiable"]
        nc_logs = emp_null_vs_nonadc[adc]["logs"]
        nc_ses = emp_null_vs_nonadc[adc]["ses"]

        for ax in axes_list:
            ocol = get_outcome_col(ax)
            # 1) vs Pooled Non-ADC Breast Oncology Comparator
            sub = df[(df["exp"] == adc) | (df["is_adc"] == 0)].copy()
            sub["expo"] = (sub["exp"] == adc).astype(int)
            a = int(sub.loc[sub["expo"] == 1, ocol].sum())
            n_e = int((sub["expo"] == 1).sum())
            c = int(sub.loc[sub["expo"] == 0, ocol].sum())
            n_u = int((sub["expo"] == 0).sum())
            crude = compute_2x2_ror_ic(a, n_e - a, c, n_u - c)

            res_m = fit_logit_safe(sub, ocol, ["expo"] + covars)
            adj = extract_term(res_m, "expo")
            if adj is None:
                adj = {"beta": crude["log_ror"], "se": crude["se"], "or": crude["ror"], "lo": crude["ror_lo"], "hi": crude["ror_hi"], "p": crude["p"], "fallback_crude": True}
            if identifiable:
                p_cal, p_boot_med, p_boot_hi = bootstrap_calibrated_p(adj["beta"], adj["se"], nc_logs, nc_ses, n_boot=400)
                loo_ps = []
                if len(nc_logs) >= 6:
                    for i_nc in range(len(nc_logs)):
                        mu_i, sig_i = fit_empirical_null(nc_logs[:i_nc] + nc_logs[i_nc + 1:], nc_ses[:i_nc] + nc_ses[i_nc + 1:])
                        loo_ps.append(calibrate_p(adj["beta"], adj["se"], mu_i, sig_i))
                loo_ps = [p for p in loo_ps if p is not None]
            else:
                p_cal, p_boot_med, p_boot_hi = None, None, None
                loo_ps = []
            p_shared = calibrate_p(adj["beta"], adj["se"], sh_mu, sh_sig)
            ev = compute_evalue(adj["or"], adj["lo"], adj["hi"], a / n_e, c / n_u)
            entry = {
                "n_exp": n_e, "a": a, "pct_exp": r_hu(100.0 * a / n_e, 2),
                "n_comp": n_u, "c": c, "pct_comp": r_hu(100.0 * c / n_u, 2),
                "crude_ror": crude["ror"], "crude_lo": crude["ror_lo"], "crude_hi": crude["ror_hi"],
                "ic": crude["ic"], "ic025": crude["ic025"], "ic975": crude["ic975"],
                "aror": adj["or"], "aror_lo": adj["lo"], "aror_hi": adj["hi"], "p_raw": adj["p"],
                "p_cal": p_cal,
                "p_cal_boot_median": p_boot_med,
                "p_cal_boot_p975": p_boot_hi,
                "p_cal_loo_min": float(min(loo_ps)) if loo_ps else None,
                "p_cal_loo_max": float(max(loo_ps)) if loo_ps else None,
                "p_cal_shared_sensitivity": p_shared,
                "calibration_identifiable": identifiable,
                "log_aror": r_hu(adj["beta"], 4), "se_aror": r_hu(adj["se"], 4),
                "evalue": ev,
            }
            primary_vs_nonadc[adc][ax] = entry
            all_cal_pvals.append(p_cal)
            cal_keys.append((adc, ax))

            # 2) vs Eribulin only
            sub_e = df[(df["exp"] == adc) | (df["exp"] == "Eribulin")].copy()
            sub_e["expo"] = (sub_e["exp"] == adc).astype(int)
            res_e = fit_logit_safe(sub_e, ocol, ["expo"] + covars)
            adj_e = extract_term(res_e, "expo")
            primary_vs_eribulin[adc][ax] = adj_e

            # 3) vs Trastuzumab+Taxane only
            sub_t = df[(df["exp"] == adc) | (df["exp"] == "Trastuzumab_Taxane")].copy()
            sub_t["expo"] = (sub_t["exp"] == adc).astype(int)
            res_t = fit_logit_safe(sub_t, ocol, ["expo"] + covars)
            adj_t = extract_term(res_t, "expo")
            primary_vs_trast_tax[adc][ax] = adj_t

    finite_idx = [i for i, p in enumerate(all_cal_pvals) if p is not None]
    q_map = {}
    if finite_idx:
        q_finite = bh_fdr([all_cal_pvals[i] for i in finite_idx])
        for i, qv in zip(finite_idx, q_finite):
            q_map[i] = float(qv)
    for i, (adc, ax) in enumerate(cal_keys):
        primary_vs_nonadc[adc][ax]["q_cal"] = q_map.get(i)

    # Also compute sub-axes (Stomatitis_only, Ocular_only, Diarrhoea_Colitis, Febrile_Neutropenia_Sepsis)
    sub_axes_vs_nonadc = {}
    for adc in adcs:
        sub_axes_vs_nonadc[adc] = {}
        for sax in SUB_AXES:
            ocol = f"sub_{sax}"
            sub = df[(df["exp"] == adc) | (df["is_adc"] == 0)].copy()
            sub["expo"] = (sub["exp"] == adc).astype(int)
            a = int(sub.loc[sub["expo"] == 1, ocol].sum())
            n_e = int((sub["expo"] == 1).sum())
            c = int(sub.loc[sub["expo"] == 0, ocol].sum())
            n_u = int((sub["expo"] == 0).sum())
            crude = compute_2x2_ror_ic(a, n_e - a, c, n_u - c)
            res_m = fit_logit_safe(sub, ocol, ["expo"] + covars)
            adj = extract_term(res_m, "expo")
            sub_axes_vs_nonadc[adc][sax] = {
                "a": a, "pct_exp": r_hu(100.0 * a / n_e, 2),
                "crude_ror": crude["ror"], "ic025": crude["ic025"],
                "aror": adj["or"] if adj else crude["ror"],
                "aror_lo": adj["lo"] if adj else crude["ror_lo"],
                "aror_hi": adj["hi"] if adj else crude["ror_hi"],
                "p": adj["p"] if adj else crude["p"],
            }

    # -----------------------------------------------------------------------
    # Formal 2x2 Target (HER2 vs TROP2) x Payload (DXd vs Non-DXd) Interaction Regression
    # -----------------------------------------------------------------------
    print("[5/9] Fitting 2x2 Target x Payload factorial interaction models & head-to-head ADC contrasts...", flush=True)
    df_4adc["her2_x_dxd"] = df_4adc["her2"] * df_4adc["dxd"]
    covars_4adc = ["age_ge65", "age_lt50", "age_miss", "sex_male", "reg_jp", "reg_euca", "reg_other", "hcp", "concom_anthra", "concom_ici", "concom_rt", "concom_her2_mab", "polypharm_ge5", "era_ge2023"]

    factorial_2x2 = {}
    for ax in axes_list + ["Stomatitis_only", "Ocular_only", "Diarrhoea_Colitis"]:
        ocol = get_outcome_col(ax) if ax in axes_list else f"sub_{ax}"
        # Main-effects model (additive decomposition)
        res_main = fit_logit_safe(df_4adc, ocol, ["her2", "dxd"] + covars_4adc)
        # Interaction model (full 2x2 factorial)
        res_int = fit_logit_safe(df_4adc, ocol, ["her2", "dxd", "her2_x_dxd"] + covars_4adc)
        factorial_2x2[ax] = {
            "main_effects": {
                "HER2_vs_TROP2": extract_term(res_main, "her2"),
                "DXd_vs_nonDXd": extract_term(res_main, "dxd"),
            },
            "interaction_model": {
                "HER2_given_nonDXd": extract_term(res_int, "her2"),
                "DXd_given_TROP2": extract_term(res_int, "dxd"),
                "HER2_x_DXd_interaction": extract_term(res_int, "her2_x_dxd"),
            },
        }

    # Direct head-to-head pairwise active-comparator contrasts inside the 2x2 matrix
    h2h_pairs = [
        ("T-DXd_vs_T-DM1", "T-DXd", "T-DM1", "Payload DXd vs DM1 (HER2 fixed)"),
        ("Dato-DXd_vs_SG", "Dato-DXd", "SG", "Payload DXd vs SN-38 (TROP2 fixed)"),
        ("T-DXd_vs_Dato-DXd", "T-DXd", "Dato-DXd", "Target HER2 vs TROP2 (DXd fixed)"),
        ("T-DM1_vs_SG", "T-DM1", "SG", "HER2-DM1 vs TROP2-SN-38"),
        ("T-DXd_vs_SG", "T-DXd", "SG", "HER2-DXd vs TROP2-SN-38"),
    ]
    head_to_head = {}
    for pname, g1, g0, desc in h2h_pairs:
        head_to_head[pname] = {"desc": desc, "g1": g1, "g0": g0, "axes": {}}
        sub = df_4adc[df_4adc["exp"].isin([g1, g0])].copy()
        sub["expo"] = (sub["exp"] == g1).astype(int)
        for ax in axes_list + ["Stomatitis_only", "Ocular_only", "Diarrhoea_Colitis"]:
            ocol = get_outcome_col(ax) if ax in axes_list else f"sub_{ax}"
            a = int(sub.loc[sub["expo"] == 1, ocol].sum())
            n1 = int((sub["expo"] == 1).sum())
            c = int(sub.loc[sub["expo"] == 0, ocol].sum())
            n0 = int((sub["expo"] == 0).sum())
            crude = compute_2x2_ror_ic(a, n1 - a, c, n0 - c)
            res_p = fit_logit_safe(sub, ocol, ["expo"] + covars_4adc)
            adj = extract_term(res_p, "expo")
            ev = compute_evalue(adj["or"], adj["lo"], adj["hi"], a / n1, c / n0) if adj else compute_evalue(crude["ror"], crude["ror_lo"], crude["ror_hi"], a / n1, c / n0)
            head_to_head[pname]["axes"][ax] = {
                "a": a, "n1": n1, "pct1": r_hu(100.0 * a / n1, 2),
                "c": c, "n0": n0, "pct0": r_hu(100.0 * c / n0, 2),
                "crude_ror": crude["ror"], "crude_lo": crude["ror_lo"], "crude_hi": crude["ror_hi"],
                "aror": adj["or"] if adj else crude["ror"],
                "aror_lo": adj["lo"] if adj else crude["ror_lo"],
                "aror_hi": adj["hi"] if adj else crude["ror_hi"],
                "p": adj["p"] if adj else crude["p"],
                "evalue": ev,
            }

    # -----------------------------------------------------------------------
    # 6-Axis De-Confounding Scorecard & Launch-Year-Matched Weber Control
    # -----------------------------------------------------------------------
    print("[6/9] Running 6-Axis De-Confounding Scorecard, Weber Launch Matching & 32-Spec Multiverse...", flush=True)
    headline_signals = [
        ("T-DXd_ILD", "T-DXd", "ILD"),
        ("Dato-DXd_ILD", "Dato-DXd", "ILD"),
        ("Dato-DXd_Stomatitis_Ocular", "Dato-DXd", "Stomatitis_Ocular"),
        ("SG_Neutropenia_Sepsis", "SG", "Neutropenia_Sepsis"),
        ("T-DM1_Cardiotox", "T-DM1", "Cardiotox"),
        ("T-DM1_Hepatotox", "T-DM1", "Hepatotox"),
    ]

    scorecard_6axis = {}
    for sname, adc, ax in headline_signals:
        ocol = get_outcome_col(ax)
        comp_other_adcs = df_4adc[df_4adc["exp"] != adc]
        # Axis 0: Crude vs Non-ADC
        sub0 = df[(df["exp"] == adc) | (df["is_adc"] == 0)].copy()
        sub0["expo"] = (sub0["exp"] == adc).astype(int)
        c0 = compute_2x2_ror_ic(int(sub0.loc[sub0["expo"] == 1, ocol].sum()), int((sub0["expo"] == 1).sum() - sub0.loc[sub0["expo"] == 1, ocol].sum()),
                                int(sub0.loc[sub0["expo"] == 0, ocol].sum()), int((sub0["expo"] == 0).sum() - sub0.loc[sub0["expo"] == 0, ocol].sum()))
        # Axis 1: Breast-Indication-Restricted on PS drug itself + Covariate Adjusted
        sub1 = sub0[sub0["breast_on_ps"] == 1]
        r1 = extract_term(fit_logit_safe(sub1, ocol, ["expo"] + covars), "expo")
        # Axis 2: Launch-Year-Matched (first 24 post-approval months inside 4-ADC space!)
        sub2 = df_4adc[df_4adc["in_launch24"] == 1].copy()
        sub2["expo"] = (sub2["exp"] == adc).astype(int)
        r2 = extract_term(fit_logit_safe(sub2, ocol, ["expo", "age_ge65", "age_miss", "sex_male", "reg_jp", "hcp"]), "expo")
        if r2 is None:
            a2 = int(sub2.loc[sub2["expo"] == 1, ocol].sum()); n2e = int((sub2["expo"] == 1).sum())
            c2 = int(sub2.loc[sub2["expo"] == 0, ocol].sum()); n2u = int((sub2["expo"] == 0).sum())
            cr2 = compute_2x2_ror_ic(a2, n2e - a2, c2, n2u - c2)
            r2 = {"or": cr2["ror"], "lo": cr2["ror_lo"], "hi": cr2["ror_hi"], "p": cr2["p"]}
        # Axis 3: Concomitant Exclusion (no anthra/ICI/RT/co-ADC)
        sub3 = sub0[sub0["no_highrisk_concom"] == 1]
        r3 = extract_term(fit_logit_safe(sub3, ocol, ["expo"] + covars), "expo")
        # Axis 4: HCP-Only Standardized (MD/PH/HP)
        sub4 = sub0[sub0["hcp"] == 1]
        r4 = extract_term(fit_logit_safe(sub4, ocol, ["expo"] + [c for c in covars if c != "hcp"]), "expo")
        # Axis 5: Demographic + Era Adjusted Full Model (= primary_vs_nonadc)
        p5 = primary_vs_nonadc[adc][ax]
        # Axis 6: Competition/Masking Removal (remove competing dominant toxicity + disease progression reports)
        mask_cond = (sub0["has_prog"] == 0)
        if ax != "ILD":
            mask_cond = mask_cond & (sub0["ax_ILD"] == 0)
        if ax != "Neutropenia_Sepsis":
            mask_cond = mask_cond & (sub0["ax_Neutropenia_Sepsis"] == 0)
        sub6 = sub0[mask_cond]
        r6 = extract_term(fit_logit_safe(sub6, ocol, ["expo"] + covars), "expo")

        scorecard_6axis[sname] = {
            "adc": adc, "axis": ax,
            "Axis0_Crude_ROR": {"or": c0["ror"], "lo": c0["ror_lo"], "hi": c0["ror_hi"], "p": c0["p"]},
            "Axis1_PS_Breast_Strict": r1,
            "Axis2_Launch24m_Weber_4ADC": r2,
            "Axis3_No_Concom_Anthra_ICI_RT": r3,
            "Axis4_HCP_Only": r4,
            "Axis5_Full_Adjusted": {"or": p5["aror"], "lo": p5["aror_lo"], "hi": p5["aror_hi"], "p": p5["p_raw"], "q_cal": p5["q_cal"]},
            "Axis6_Competition_Masking_Removed": r6,
        }

    # Full Launch-Year-Matched (first 24 post-approval months) 4-ADC matrix
    df_l24 = df_4adc[df_4adc["in_launch24"] == 1].copy()
    weber_launch24 = {"n_by_adc": {a: int((df_l24["exp"] == a).sum()) for a in adcs}, "axes": {}}
    for ax in axes_list:
        ocol = get_outcome_col(ax)
        weber_launch24["axes"][ax] = {}
        for adc in adcs:
            sub = df_l24.copy()
            sub["expo"] = (sub["exp"] == adc).astype(int)
            a = int(sub.loc[sub["expo"] == 1, ocol].sum()); ne = int((sub["expo"] == 1).sum())
            c = int(sub.loc[sub["expo"] == 0, ocol].sum()); nu = int((sub["expo"] == 0).sum())
            cr = compute_2x2_ror_ic(a, ne - a, c, nu - c)
            weber_launch24["axes"][ax][adc] = {
                "a": a, "n": ne, "pct": r_hu(100.0 * a / ne, 2) if ne else None,
                "ror": cr["ror"], "lo": cr["ror_lo"], "hi": cr["ror_hi"], "ic025": cr["ic025"], "p": cr["p"],
            }

    # 32-Specification Multiverse Sensitivity Analysis (2^5 = 32 specs)
    # Dims: (1) Comp: Non-ADC vs Other-3-ADCs; (2) Reporter: All vs HCP-only;
    #       (3) Concom: All vs No-Anthra/ICI/RT/CoADC; (4) Clean: Primary vs Strict-Zero-MedErr-&-Zero-Prog;
    #       (5) Era: All-years vs Contemporary >=2020
    multiverse = {}
    for sname, adc, ax in headline_signals:
        ocol = get_outcome_col(ax)
        specs = []
        spec_id = 0
        for comp_mode in ("NonADC", "OtherADCs"):
            base_df = df[(df["exp"] == adc) | (df["is_adc"] == 0)] if comp_mode == "NonADC" else df_4adc
            for hcp_mode in ("All", "HCP_only"):
                for conc_mode in ("All", "No_HighRisk_Concom"):
                    for clean_mode in ("Primary", "Zero_MedErr_Prog"):
                        for era_mode in ("All_Years", "Era_2020_2026"):
                            spec_id += 1
                            s = base_df
                            if hcp_mode == "HCP_only":
                                s = s[s["hcp"] == 1]
                            if conc_mode == "No_HighRisk_Concom":
                                s = s[s["no_highrisk_concom"] == 1]
                            if clean_mode == "Zero_MedErr_Prog":
                                s = s[(s["has_any_mederr"] == 0) & (s["has_prog"] == 0)]
                            if era_mode == "Era_2020_2026":
                                s = s[s["ryear"].fillna(0) >= 2020]
                            s = s.copy()
                            s["expo"] = (s["exp"] == adc).astype(int)
                            ne = int((s["expo"] == 1).sum())
                            nu = int((s["expo"] == 0).sum())
                            a = int(s.loc[s["expo"] == 1, ocol].sum())
                            c = int(s.loc[s["expo"] == 0, ocol].sum())
                            covs_use = [cv for cv in ["age_ge65", "age_miss", "sex_male", "reg_jp", "reg_euca", "hcp", "polypharm_ge5"] if not (hcp_mode == "HCP_only" and cv == "hcp")]
                            r_m = extract_term(fit_logit_safe(s, ocol, ["expo"] + covs_use), "expo")
                            if r_m is None:
                                cr = compute_2x2_ror_ic(a, ne - a, c, nu - c)
                                est_or, lo, hi, pv = cr["ror"], cr["ror_lo"], cr["ror_hi"], cr["p"]
                            else:
                                est_or, lo, hi, pv = r_m["or"], r_m["lo"], r_m["hi"], r_m["p"]
                            specs.append({
                                "spec_id": spec_id, "comp": comp_mode, "hcp": hcp_mode,
                                "concom": conc_mode, "clean": clean_mode, "era": era_mode,
                                "n_exp": ne, "a": a, "or": est_or, "lo": lo, "hi": hi, "p": pv,
                                "sig_pos": int(lo > 1.0 and pv < 0.05),
                            })
        ors = [sp["or"] for sp in specs if sp["or"] is not None]
        n_sig = sum(sp["sig_pos"] for sp in specs)
        specs_other = [sp for sp in specs if sp["comp"] == "OtherADCs"]
        specs_nonadc = [sp for sp in specs if sp["comp"] == "NonADC"]
        multiverse[sname] = {
            "n_specs": len(specs),
            "n_sig_pos": int(n_sig),
            "pct_sig_pos": r_hu(100.0 * n_sig / len(specs), 1),
            "n_sig_other_adcs": int(sum(sp["sig_pos"] for sp in specs_other)),
            "median_or_other_adcs": r_hu(float(np.median([sp["or"] for sp in specs_other])), 2),
            "n_sig_nonadc": int(sum(sp["sig_pos"] for sp in specs_nonadc)),
            "median_or_nonadc": r_hu(float(np.median([sp["or"] for sp in specs_nonadc])), 2),
            "median_or": r_hu(float(np.median(ors)), 2),
            "iqr_q25": r_hu(float(np.percentile(ors, 25)), 2),
            "iqr_q75": r_hu(float(np.percentile(ors, 75)), 2),
            "min_or": r_hu(float(np.min(ors)), 2),
            "max_or": r_hu(float(np.max(ors)), 2),
            "specs": specs,
        }
        print(f"  Multiverse {sname:28s}: med={multiverse[sname]['median_or']} (OtherADCs={multiverse[sname]['median_or_other_adcs']} [{multiverse[sname]['n_sig_other_adcs']}/16], NonADC={multiverse[sname]['median_or_nonadc']} [{multiverse[sname]['n_sig_nonadc']}/16]), total sig={n_sig}/32", flush=True)

    # -----------------------------------------------------------------------
    # Weibull Time-to-Event Modeling + Missingness SMD Audit
    # -----------------------------------------------------------------------
    print("[7/9] Fitting Weibull TTO models (Primary TTD & Secondary ITR) + Missingness SMD Audit...", flush=True)
    missingness_smd = {}
    for adc in adcs:
        sub = df_4adc[df_4adc["exp"] == adc]
        has_ttd = sub["ttd_days"].notna()
        has_itr = sub["itr_days"].notna()
        missingness_smd[adc] = {
            "n_total": int(len(sub)),
            "ttd_available_n": int(has_ttd.sum()),
            "ttd_available_pct": r_hu(100.0 * has_ttd.mean(), 1),
            "itr_available_n": int(has_itr.sum()),
            "itr_available_pct": r_hu(100.0 * has_itr.mean(), 1),
            "smd_ttd_vs_missing": {
                "age": compute_smd(sub.loc[has_ttd, "age"], sub.loc[~has_ttd, "age"], binary=False),
                "female": compute_smd(sub.loc[has_ttd, "sex_female"], sub.loc[~has_ttd, "sex_female"], binary=True),
                "hcp": compute_smd(sub.loc[has_ttd, "hcp"], sub.loc[~has_ttd, "hcp"], binary=True),
                "japan": compute_smd(sub.loc[has_ttd, "reg_jp"], sub.loc[~has_ttd, "reg_jp"], binary=True),
                "death": compute_smd(sub.loc[has_ttd, "death"], sub.loc[~has_ttd, "death"], binary=True),
                "ild": compute_smd(sub.loc[has_ttd, "ax_ILD"], sub.loc[~has_ttd, "ax_ILD"], binary=True),
            },
            "smd_itr_vs_missing": {
                "age": compute_smd(sub.loc[has_itr, "age"], sub.loc[~has_itr, "age"], binary=False),
                "female": compute_smd(sub.loc[has_itr, "sex_female"], sub.loc[~has_itr, "sex_female"], binary=True),
                "hcp": compute_smd(sub.loc[has_itr, "hcp"], sub.loc[~has_itr, "hcp"], binary=True),
                "japan": compute_smd(sub.loc[has_itr, "reg_jp"], sub.loc[~has_itr, "reg_jp"], binary=True),
                "death": compute_smd(sub.loc[has_itr, "death"], sub.loc[~has_itr, "death"], binary=True),
                "ild": compute_smd(sub.loc[has_itr, "ax_ILD"], sub.loc[~has_itr, "ax_ILD"], binary=True),
            },
        }

    weibull_tto = {"primary_ttd": {}, "secondary_itr": {}}
    tto_targets = [
        ("T-DXd", "ILD"), ("Dato-DXd", "ILD"), ("T-DM1", "ILD"), ("SG", "ILD"),
        ("T-DXd", "Cardiotox"), ("T-DM1", "Cardiotox"),
        ("T-DXd", "Hepatotox"), ("T-DM1", "Hepatotox"),
        ("SG", "Neutropenia_Sepsis"), ("T-DXd", "Neutropenia_Sepsis"), ("T-DM1", "Neutropenia_Sepsis"),
        ("Dato-DXd", "Stomatitis_Ocular"), ("T-DXd", "Stomatitis_Ocular"), ("T-DM1", "Stomatitis_Ocular"),
    ]
    for adc, ax in tto_targets:
        key = f"{adc}_{ax}"
        sub = df_4adc[(df_4adc["exp"] == adc) & (df_4adc[get_outcome_col(ax)] == 1)]
        weibull_tto["primary_ttd"][key] = fit_weibull_bootstrap(sub["ttd_days"].dropna().values)
        weibull_tto["secondary_itr"][key] = fit_weibull_bootstrap(sub["itr_days"].dropna().values)

    # Also East-vs-West TTO comparison for T-DXd ILD
    sub_tdxd_ild = df_4adc[(df_4adc["exp"] == "T-DXd") & (df_4adc["ax_ILD"] == 1)]
    weibull_tto["tdxd_ild_by_region"] = {
        "JP_ttd": fit_weibull_bootstrap(sub_tdxd_ild.loc[sub_tdxd_ild["region"] == "JP", "ttd_days"].dropna().values),
        "West_ttd": fit_weibull_bootstrap(sub_tdxd_ild.loc[sub_tdxd_ild["region"].isin(["US", "EU_CA"]), "ttd_days"].dropna().values),
        "JP_itr": fit_weibull_bootstrap(sub_tdxd_ild.loc[sub_tdxd_ild["region"] == "JP", "itr_days"].dropna().values),
        "West_itr": fit_weibull_bootstrap(sub_tdxd_ild.loc[sub_tdxd_ild["region"].isin(["US", "EU_CA"]), "itr_days"].dropna().values),
    }

    def _dated(frame, col):
        n = int(len(frame))
        k = int(frame[col].notna().sum()) if n else 0
        return {"n": n, "n_dated": k, "pct": r_hu(100.0 * k / n, 1) if n else None}

    jp_ild = sub_tdxd_ild[sub_tdxd_ild["region"] == "JP"]
    west_ild = sub_tdxd_ild[sub_tdxd_ild["region"].isin(["US", "EU_CA"])]
    weibull_tto["clock"] = {
        "primary_ttd": "exposure_span_latest_stop_minus_earliest_start",
        "secondary_itr": "initial_receipt_minus_earliest_start",
        "event_onset_in_openfda": False,
        "tdxd_ild_ttd_jp": _dated(jp_ild, "ttd_days"),
        "tdxd_ild_ttd_west": _dated(west_ild, "ttd_days"),
        "tdxd_ild_itr_jp": _dated(jp_ild, "itr_days"),
        "tdxd_ild_itr_west": _dated(west_ild, "itr_days"),
    }

    # -----------------------------------------------------------------------
    # East-vs-West (Japan vs US vs Europe/Canada) Multi-Regional Replication & CFR Disparity
    # -----------------------------------------------------------------------
    print("[8/9] Computing Multi-Regional (JP vs US vs EU/CA) Replication & East-West CFR Disparity...", flush=True)
    regions_3 = ["JP", "US", "EU_CA"]
    regional_replication = {}
    for sname, adc, ax in headline_signals:
        ocol = get_outcome_col(ax)
        reg_res = {}
        log_ors, ses, log_pos, se_pos = [], [], [], []
        for reg in regions_3:
            sub = df[(df["region"] == reg) & ((df["exp"] == adc) | (df["is_adc"] == 0))].copy()
            sub["expo"] = (sub["exp"] == adc).astype(int)
            ne = int((sub["expo"] == 1).sum()); nu = int((sub["expo"] == 0).sum())
            a = int(sub.loc[sub["expo"] == 1, ocol].sum()); c = int(sub.loc[sub["expo"] == 0, ocol].sum())
            if ne < 5 or nu < 5:
                reg_res[reg] = {"n_exp": ne, "a": a, "n_comp": nu, "c": c, "skipped": True}
                continue
            zero_cell = min(a, ne - a, c, nu - c) == 0
            cr = compute_2x2_ror_ic(a, ne - a, c, nu - c, sweeting=True)
            adj = None
            if not zero_cell:
                adj = extract_term(fit_logit_safe(sub, ocol, ["expo", "age_ge65", "age_miss", "sex_male", "hcp", "polypharm_ge5"]), "expo")
            if adj is not None and adj["se"] < 2.5:
                est, estimator = adj, "mle"
            else:
                cols = ["expo"]
                for col in ("age_ge65", "age_miss", "sex_male", "hcp", "polypharm_ge5"):
                    if sub[col].nunique() > 1 and float(sub[col].std()) > 1e-8:
                        cols.append(col)
                Xdf = sm.add_constant(sub[cols].astype(float), has_constant="add")
                fr = firth_logit(sub[ocol].astype(float).values, Xdf.values)
                est, estimator = None, "firth"
                if fr is not None and "expo" in Xdf.columns:
                    j = list(Xdf.columns).index("expo")
                    est = or_from_beta(float(fr[0][j]), float(fr[1][j]))
                if est is None:
                    est = {"beta": cr["log_ror"], "se": cr["se"], "or": cr["ror"], "lo": cr["ror_lo"], "hi": cr["ror_hi"], "p": cr["p"]}
                    estimator = "sweeting"
            reg_res[reg] = {
                "n_exp": ne, "a": a, "pct_exp": r_hu(100.0 * a / ne, 2),
                "n_comp": nu, "c": c, "pct_comp": r_hu(100.0 * c / nu, 2),
                "aror": est["or"], "lo": est["lo"], "hi": est["hi"], "p": est["p"],
                "ic025": cr["ic025"], "estimator": estimator, "zero_cell": bool(zero_cell),
                "log_or": est["beta"], "se": est["se"],
            }
            log_ors.append(est["beta"])
            ses.append(est["se"])
            if a >= 1 and c >= 1:
                log_pos.append(est["beta"])
                se_pos.append(est["se"])
        regional_replication[sname] = {
            "by_region": reg_res,
            "random_effects_meta": dl_meta_analysis(log_ors, ses),
            "positive_cells_only_meta": dl_meta_analysis(log_pos, se_pos),
        }

    # East-vs-West CFR Disparity Table (Crude, HCP-only Serious, Non-Progression, ILD-specific, & Internal Ratio-of-Ratios!)
    east_west_cfr = {"by_adc_region": {}, "ild_cfr_by_region": {}, "jp_vs_west_models": {}, "ild_fatal_predictors": {}}
    for adc in adcs:
        east_west_cfr["by_adc_region"][adc] = {}
        for reg in regions_3 + ["West_Pooled"]:
            sub = df_4adc[(df_4adc["exp"] == adc) & (df_4adc["region"].isin(["US", "EU_CA"]) if reg == "West_Pooled" else df_4adc["region"] == reg)]
            sub_hcp_ser = sub[(sub["hcp"] == 1) & (sub["serious"] == 1)]
            sub_ild = sub[sub["ax_ILD"] == 1]
            sub_ild_hcp = sub_hcp_ser[sub_hcp_ser["ax_ILD"] == 1]
            sub_nonild_hcp = sub_hcp_ser[sub_hcp_ser["ax_ILD"] == 0]
            n = len(sub); n_hs = len(sub_hcp_ser); n_ild = len(sub_ild); n_ild_h = len(sub_ild_hcp); n_nild_h = len(sub_nonild_hcp)
            cfr_all = 100.0 * sub["death"].mean() if n else None
            cfr_hs = 100.0 * sub_hcp_ser["death"].mean() if n_hs else None
            cfr_nonprog_hs = 100.0 * sub_hcp_ser["death_nonprog"].mean() if n_hs else None
            ild_share = 100.0 * sub["ax_ILD"].mean() if n else None
            ild_share_hs = 100.0 * sub_hcp_ser["ax_ILD"].mean() if n_hs else None
            ild_cfr = 100.0 * sub_ild["death"].mean() if n_ild else None
            ild_cfr_hs = 100.0 * sub_ild_hcp["death"].mean() if n_ild_h else None
            nonild_cfr_hs = 100.0 * sub_nonild_hcp["death"].mean() if n_nild_h else None
            ild_cfr_nonprog_hs = 100.0 * sub_ild_hcp["death_nonprog"].mean() if n_ild_h else None
            east_west_cfr["by_adc_region"][adc][reg] = {
                "n": int(n), "death_n": int(sub["death"].sum()), "crude_cfr_pct": r_hu(cfr_all, 1),
                "n_hcp_ser": int(n_hs), "death_hcp_ser_n": int(sub_hcp_ser["death"].sum()),
                "hcp_ser_cfr_pct": r_hu(cfr_hs, 1),
                "hcp_ser_nonprog_cfr_pct": r_hu(cfr_nonprog_hs, 1),
                "ild_n": int(n_ild), "ild_share_pct": r_hu(ild_share, 1),
                "ild_hcp_ser_n": int(n_ild_h), "ild_hcp_ser_share_pct": r_hu(ild_share_hs, 1),
                "ild_death_n": int(sub_ild["death"].sum()), "ild_cfr_pct": r_hu(ild_cfr, 1),
                "ild_hcp_ser_death_n": int(sub_ild_hcp["death"].sum()), "ild_hcp_ser_cfr_pct": r_hu(ild_cfr_hs, 1),
                "ild_hcp_ser_nonprog_cfr_pct": r_hu(ild_cfr_nonprog_hs, 1),
                "nonild_hcp_ser_cfr_pct": r_hu(nonild_cfr_hs, 1),
                "within_reg_ild_vs_nonild_cfr_ratio": r_hu(ild_cfr_hs / nonild_cfr_hs, 2) if (ild_cfr_hs is not None and nonild_cfr_hs and nonild_cfr_hs > 0) else None,
            }

    # Formal Japan vs West (US & EU/CA) adjusted logistic models inside HCP-only serious reports
    for adc in adcs:
        sub_jw = df_4adc[(df_4adc["exp"] == adc) & (df_4adc["region"].isin(["JP", "US", "EU_CA"])) & (df_4adc["hcp"] == 1) & (df_4adc["serious"] == 1)].copy()
        sub_jw["is_jp"] = (sub_jw["region"] == "JP").astype(int)
        m_ild = extract_term(fit_logit_safe(sub_jw, "ax_ILD", ["is_jp", "age_ge65", "age_miss", "sex_male", "polypharm_ge5"]), "is_jp")
        m_death = extract_term(fit_logit_safe(sub_jw, "death", ["is_jp", "age_ge65", "age_miss", "sex_male", "polypharm_ge5"]), "is_jp")
        m_death_np = extract_term(fit_logit_safe(sub_jw, "death_nonprog", ["is_jp", "age_ge65", "age_miss", "sex_male", "polypharm_ge5"]), "is_jp")
        # Interaction: does Japan amplify ILD fatality MORE than non-ILD fatality? (Ratio of Ratios!)
        sub_jw["jp_x_ild"] = sub_jw["is_jp"] * sub_jw["ax_ILD"]
        m_ror_int = extract_term(fit_logit_safe(sub_jw, "death", ["is_jp", "ax_ILD", "jp_x_ild", "age_ge65", "age_miss", "sex_male"]), "jp_x_ild")
        # Also Japan vs US specifically and Japan vs EU/CA specifically for ILD reporting & ILD CFR
        sub_ild_jw = sub_jw[sub_jw["ax_ILD"] == 1]
        m_ild_death = extract_term(fit_logit_safe(sub_ild_jw, "death", ["is_jp", "age_ge65", "age_miss", "sex_male"]), "is_jp")
        m_ild_death_np = extract_term(fit_logit_safe(sub_ild_jw, "death_nonprog", ["is_jp", "age_ge65", "age_miss", "sex_male"]), "is_jp")
        east_west_cfr["jp_vs_west_models"][adc] = {
            "n_hcp_ser_jw": int(len(sub_jw)),
            "n_ild_hcp_ser_jw": int(len(sub_ild_jw)),
            "jp_vs_west_ild_reporting_aOR": m_ild,
            "jp_vs_west_all_death_aOR": m_death,
            "jp_vs_west_nonprog_death_aOR": m_death_np,
            "jp_vs_west_ild_fatality_aOR": m_ild_death,
            "jp_vs_west_ild_nonprog_fatality_aOR": m_ild_death_np,
            "jp_x_ild_fatality_interaction_ROR": m_ror_int,
        }

    # Multivariable predictors of Fatal Outcome among ALL 4-ADC ILD cases (HCP serious & all)
    sub_all_ild = df_4adc[(df_4adc["ax_ILD"] == 1) & (df_4adc["region"].isin(["JP", "US", "EU_CA"]))].copy()
    sub_all_ild["is_jp"] = (sub_all_ild["region"] == "JP").astype(int)
    sub_all_ild["is_tdxd"] = (sub_all_ild["exp"] == "T-DXd").astype(int)
    sub_all_ild["is_dxd"] = (sub_all_ild["dxd"] == 1).astype(int)
    res_ild_pred = fit_logit_safe(sub_all_ild, "death", ["is_jp", "age_ge65", "age_miss", "sex_male", "is_tdxd", "concom_ici", "concom_rt", "hcp", "polypharm_ge5"])
    res_ild_pred_np = fit_logit_safe(sub_all_ild, "death_nonprog", ["is_jp", "age_ge65", "age_miss", "sex_male", "is_tdxd", "concom_ici", "concom_rt", "hcp", "polypharm_ge5"])
    east_west_cfr["ild_fatal_predictors"] = {
        "n_ild_jp_west": int(len(sub_all_ild)),
        "n_deaths": int(sub_all_ild["death"].sum()),
        "n_deaths_nonprog": int(sub_all_ild["death_nonprog"].sum()),
        "all_cause_death": {t: extract_term(res_ild_pred, t) for t in ["is_jp", "age_ge65", "sex_male", "is_tdxd", "concom_ici", "concom_rt", "hcp", "polypharm_ge5"]},
        "nonprog_death": {t: extract_term(res_ild_pred_np, t) for t in ["is_jp", "age_ge65", "sex_male", "is_tdxd", "concom_ici", "concom_rt", "hcp", "polypharm_ge5"]},
    }

    # Also audit occurcountry-only vs fallback sensitivity for Japan T-DXd ILD
    sub_oc_only = df_4adc[(df_4adc["exp"] == "T-DXd") & (df_4adc["oc"].isin(["JP", "US"] + list(EU_CA_CODES))) & (df_4adc["hcp"] == 1) & (df_4adc["serious"] == 1)].copy()
    sub_oc_only["is_jp_oc"] = (sub_oc_only["oc"] == "JP").astype(int)
    east_west_cfr["occurcountry_only_audit_tdxd"] = {
        "n_jp_oc": int((sub_oc_only["is_jp_oc"] == 1).sum()),
        "n_west_oc": int((sub_oc_only["is_jp_oc"] == 0).sum()),
        "ild_reporting_aOR": extract_term(fit_logit_safe(sub_oc_only, "ax_ILD", ["is_jp_oc", "age_ge65", "age_miss", "sex_male"]), "is_jp_oc"),
        "ild_fatality_aOR": extract_term(fit_logit_safe(sub_oc_only[sub_oc_only["ax_ILD"] == 1], "death", ["is_jp_oc", "age_ge65", "age_miss", "sex_male"]), "is_jp_oc"),
        "ild_reaction_linked_fatality_aOR": extract_term(fit_logit_safe(sub_oc_only[sub_oc_only["ax_ILD"] == 1], "death_pt_ILD", ["is_jp_oc", "age_ge65", "age_miss", "sex_male"]), "is_jp_oc"),
    }

    # Serious healthcare-professional restriction discards very different fractions of each region.
    # Reaction-linked death counts outcome code 5 on an ILD preferred term. Conditional
    # non-progression fatality removes progression reports from the denominator.
    retention = {}
    for adc in adcs:
        retention[adc] = {}
        for reg in regions_3:
            sub_r = df_4adc[(df_4adc["exp"] == adc) & (df_4adc["region"] == reg)]
            n_r = int(len(sub_r))
            n_keep = int(((sub_r["hcp"] == 1) & (sub_r["serious"] == 1)).sum()) if n_r else 0
            retention[adc][reg] = {"n": n_r, "n_serious_hcp": n_keep, "retention_pct": r_hu(100.0 * n_keep / n_r, 1) if n_r else None}
    east_west_cfr["serious_hcp_retention"] = retention

    for adc in adcs:
        sub_jw = df_4adc[(df_4adc["exp"] == adc) & (df_4adc["region"].isin(["JP", "US", "EU_CA"])) & (df_4adc["hcp"] == 1) & (df_4adc["serious"] == 1)].copy()
        sub_jw["is_jp"] = (sub_jw["region"] == "JP").astype(int)
        sub_ild = sub_jw[sub_jw["ax_ILD"] == 1]
        sub_np = sub_ild[sub_ild["has_prog"] == 0]
        preds = ["is_jp", "age_ge65", "age_miss", "sex_male"]
        east_west_cfr["jp_vs_west_models"][adc]["jp_vs_west_ild_reaction_linked_fatality_aOR"] = extract_term(fit_logit_safe(sub_ild, "death_pt_ILD", preds), "is_jp")
        east_west_cfr["jp_vs_west_models"][adc]["jp_vs_west_ild_conditional_nonprog_aOR"] = extract_term(fit_logit_safe(sub_np, "death", preds), "is_jp")
        east_west_cfr["jp_vs_west_models"][adc]["jp_vs_west_ild_conditional_reaction_linked_aOR"] = extract_term(fit_logit_safe(sub_np, "death_pt_ILD", preds), "is_jp")
        east_west_cfr["jp_vs_west_models"][adc]["n_ild_nonprog_hcp_ser"] = int(len(sub_np))
        for reg in regions_3 + ["West_Pooled"]:
            if reg == "West_Pooled":
                sub_reg = sub_ild[sub_ild["region"].isin(["US", "EU_CA"])]
            else:
                sub_reg = sub_ild[sub_ild["region"] == reg]
            sub_reg_np = sub_reg[sub_reg["has_prog"] == 0]
            rec = east_west_cfr["by_adc_region"][adc][reg]
            rec["ild_hcp_reaction_linked_death_n"] = int(sub_reg["death_pt_ILD"].sum()) if len(sub_reg) else 0
            rec["ild_hcp_reaction_linked_cfr_pct"] = r_hu(100.0 * sub_reg["death_pt_ILD"].mean(), 1) if len(sub_reg) else None
            rec["ild_hcp_nonprog_n"] = int(len(sub_reg_np))
            rec["ild_hcp_nonprog_death_n"] = int(sub_reg_np["death"].sum()) if len(sub_reg_np) else 0
            rec["ild_hcp_nonprog_reaction_linked_death_n"] = int(sub_reg_np["death_pt_ILD"].sum()) if len(sub_reg_np) else 0
            rec["ild_hcp_conditional_nonprog_cfr_pct"] = r_hu(100.0 * sub_reg_np["death"].mean(), 1) if len(sub_reg_np) else None
            rec["ild_hcp_conditional_reaction_linked_cfr_pct"] = r_hu(100.0 * sub_reg_np["death_pt_ILD"].mean(), 1) if len(sub_reg_np) else None

    res_linked = fit_logit_safe(sub_all_ild, "death_pt_ILD", ["is_jp", "age_ge65", "age_miss", "sex_male", "is_tdxd", "concom_ici", "hcp", "polypharm_ge5"])
    east_west_cfr["ild_fatal_predictors"]["reaction_linked_death"] = {
        t: extract_term(res_linked, t) for t in ["is_jp", "age_ge65", "sex_male", "is_tdxd", "concom_ici", "hcp", "polypharm_ge5"]
    }
    east_west_cfr["ild_fatal_predictors"]["n_reaction_linked_deaths"] = int(sub_all_ild["death_pt_ILD"].sum())

    # -----------------------------------------------------------------------
    # External Calibration vs 11 Pivotal Breast ADC RCTs (CT.gov v2) & FDA USPI
    # -----------------------------------------------------------------------
    print("[9/9] Parsing 11 Pivotal CT.gov RCTs + FDA USPI benchmarks & computing FAERS-vs-RCT calibration...", flush=True)
    rct_uspi = parse_rct_and_uspi()

    # Correlate FAERS reporting share (%) AND FAERS calibrated aROR vs CT.gov pooled RCT incidence (%) across 4 ADCs x 5 non-fatal axes (N=20)
    cal_pairs = []
    for adc in adcs:
        for ax in ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_Ocular"]:
            faers_share = primary_vs_nonadc[adc][ax]["pct_exp"]
            faers_aror = primary_vs_nonadc[adc][ax]["aror"]
            rct_sae = rct_uspi["pooled_by_adc"][adc]["axes_sae_pct"][ax]
            rct_any = rct_uspi["pooled_by_adc"][adc]["axes_any_pct"][ax]
            rct_max = rct_uspi["pooled_by_adc"][adc]["axes_sae_maxpt_pct"][ax]
            cal_pairs.append({
                "adc": adc, "axis": ax,
                "faers_pct": faers_share, "faers_aror": faers_aror,
                "rct_sae_pct": rct_sae, "rct_sae_maxpt_pct": rct_max, "rct_any_pct": rct_any,
            })
    rho_share_any, p_share_any = stats.spearmanr([x["faers_pct"] for x in cal_pairs], [x["rct_any_pct"] for x in cal_pairs])
    rho_share_sae, p_share_sae = stats.spearmanr([x["faers_pct"] for x in cal_pairs], [x["rct_sae_pct"] for x in cal_pairs])
    rho_share_max, p_share_max = stats.spearmanr([x["faers_pct"] for x in cal_pairs], [x["rct_sae_maxpt_pct"] for x in cal_pairs])
    rho_aror_sae, p_aror_sae = stats.spearmanr([x["faers_aror"] for x in cal_pairs], [x["rct_sae_pct"] for x in cal_pairs])
    rho_aror_any, p_aror_any = stats.spearmanr([x["faers_aror"] for x in cal_pairs], [x["rct_any_pct"] for x in cal_pairs])

    axes5 = ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_Ocular"]

    def drug_block_permutation(rct_key):
        labels = list(adcs)
        faers_m = {adc: [primary_vs_nonadc[adc][ax]["pct_exp"] for ax in axes5] for adc in labels}
        rct_m = {adc: [rct_uspi["pooled_by_adc"][adc][rct_key][ax] for ax in axes5] for adc in labels}

        def rho(order):
            f_vals, r_vals = [], []
            for i, adc in enumerate(labels):
                src = labels[order[i]]
                f_vals.extend(faers_m[adc])
                r_vals.extend(rct_m[src])
            val = stats.spearmanr(f_vals, r_vals).correlation
            return float(val) if np.isfinite(val) else 0.0

        obs = rho(tuple(range(len(labels))))
        rhos = [rho(p) for p in permutations(range(len(labels)))]
        p_perm = float(np.mean([abs(v) + 1e-12 >= abs(obs) for v in rhos]))
        return {"rho": r_hu(obs, 3), "p": p_perm, "n_permutations": len(rhos)}

    rct_calibration = {
        "n_pairs": len(cal_pairs),
        "spearman_faers_share_vs_rct_any": {"rho": r_hu(float(rho_share_any), 3), "p": float(p_share_any), "assumption": "twenty pairs treated as independent"},
        "spearman_faers_share_vs_rct_sae": {"rho": r_hu(float(rho_share_sae), 3), "p": float(p_share_sae), "assumption": "twenty pairs treated as independent; summed preferred terms can count one participant more than once"},
        "spearman_faers_share_vs_rct_sae_maxpt": {"rho": r_hu(float(rho_share_max), 3), "p": float(p_share_max), "assumption": "maximum single preferred term, a lower bound that does not add preferred terms"},
        "spearman_faers_aror_vs_rct_sae": {"rho": r_hu(float(rho_aror_sae), 3), "p": float(p_aror_sae)},
        "spearman_faers_aror_vs_rct_any": {"rho": r_hu(float(rho_aror_any), 3), "p": float(p_aror_any)},
        "drug_block_permutation_summed_sae": drug_block_permutation("axes_sae_pct"),
        "drug_block_permutation_maxpt": drug_block_permutation("axes_sae_maxpt_pct"),
        "within_trial": rct_uspi.get("within_trial"),
        "pairs": cal_pairs,
    }

    # -----------------------------------------------------------------------
    # Freeze master_results.json & CSV Tables
    # -----------------------------------------------------------------------
    master = {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "cohort_flow": flow,
        "table1_baseline": table1,
        "negative_controls_30": neg_controls_30,
        "shared_empirical_null": shared_empirical_null,
        "empirical_null_vs_nonadc": emp_null_vs_nonadc,
        "inference_notes": {
            "factorial": "Each target-by-payload cell is a single drug. The HER2, DXd, and interaction terms reparameterise four drug-specific log-odds and are not separately identified biological effects.",
            "calibration": "Nulls are fit to covariate-adjusted negative-control log-odds ratios. Calibrated P values are withheld when fewer than five controls are informative.",
            "regional_meta": "Zero-event regions stay in the primary random-effects meta-analysis through Firth or Sweeting estimates.",
            "fatality": "Reaction-linked death requires outcome code 5 on a preferred term in the organ set. Conditional non-progression fatality drops progression reports from the denominator.",
            "timing": "openFDA does not release the FAERS event date. Weibull models describe exposure span and reporting interval among reports with dates.",
            "radiation_covariate": "Radiotherapy is taken from drug and indication text. Radiation pneumonitis is not used to set the covariate.",
        },
        "negative_control_details": neg_control_details,
        "primary_vs_nonadc": primary_vs_nonadc,
        "primary_vs_eribulin": primary_vs_eribulin,
        "primary_vs_trast_tax": primary_vs_trast_tax,
        "sub_axes_vs_nonadc": sub_axes_vs_nonadc,
        "factorial_2x2": factorial_2x2,
        "head_to_head": head_to_head,
        "scorecard_6axis": scorecard_6axis,
        "weber_launch24": weber_launch24,
        "multiverse_32": multiverse,
        "missingness_smd": missingness_smd,
        "weibull_tto": weibull_tto,
        "regional_replication": regional_replication,
        "east_west_cfr": east_west_cfr,
        "rct_uspi": rct_uspi,
        "rct_calibration": rct_calibration,
    }

    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # Save lightweight plotting/verification case-level summary parquet/csv (TTO arrays for Figure 4 KM/CDF!)
    tto_export = df_4adc[["id", "exp", "region", "hcp", "serious", "death", "death_nonprog", "ax_ILD", "ax_Cardiotox", "ax_Hepatotox", "ax_Neutropenia_Sepsis", "ax_Stomatitis_Ocular", "ttd_days", "itr_days", "ryear", "in_launch24"]].copy()
    tto_export.to_csv(RES_DIR / "adc_case_level_tto.csv.gz", index=False, compression="gzip")

    # Export key CSV tables to _WORK/05_tables/
    pd.DataFrame(rct_uspi["per_trial"]).to_csv(TAB_DIR / "table_s_rct_per_trial.csv", index=False)
    pd.DataFrame(cal_pairs).to_csv(TAB_DIR / "table_s_faers_vs_rct_calibration.csv", index=False)

    # Print comprehensive headline summary
    print("\n" + "=" * 78)
    print("HEADLINE RESULTS SUMMARY (FROZEN -> master_results.json)")
    print("=" * 78)
    print(f"Cohort Flow: Raw={flow['n_total_pulled']} -> ExactDedup={flow['n_after_exact_dedup']} -> Final={flow['n_final_analytic']} (4 ADCs={flow['n_final_4adcs']}, Non-ADC={flow['n_final_non_adc']})")
    print("Final N by exposure:", flow["n_final_by_exp"])
    print("\n--- Primary aROR (vs Pooled Non-ADC Breast Comparator) ---")
    for ax in axes_list:
        line = f"  {ax:20s}: "
        parts = []
        for adc in adcs:
            e = primary_vs_nonadc[adc][ax]
            qv = e["q_cal"]
            qtxt = "NA" if qv is None else f"{qv:.3g}"
            parts.append(f"{adc}={e['aror']} ({e['aror_lo']}-{e['aror_hi']}, q_cal={qtxt}, IC025={e['ic025']})")
        print(line + " | ".join(parts))
    print("\n--- 2x2 Factorial Main Effects & Interaction (within 4 ADCs) ---")
    for ax in axes_list + ["Stomatitis_only", "Ocular_only", "Diarrhoea_Colitis"]:
        me = factorial_2x2[ax]["main_effects"]
        im = factorial_2x2[ax]["interaction_model"]
        h = me["HER2_vs_TROP2"]; d = me["DXd_vs_nonDXd"]; ix = im["HER2_x_DXd_interaction"]
        hs = f"{h['or']} ({h['lo']}-{h['hi']}, p={h['p']:.2g})" if h else "NA"
        ds = f"{d['or']} ({d['lo']}-{d['hi']}, p={d['p']:.2g})" if d else "NA"
        is_ = f"{ix['or']} ({ix['lo']}-{ix['hi']}, p={ix['p']:.2g})" if ix else "NA"
        print(f"  {ax:20s}: HER2={hs} | DXd={ds} | Int={is_}")
    print("\n--- East-vs-West HCP Serious ILD & CFR Disparity ---")
    for adc in adcs:
        jp = east_west_cfr["by_adc_region"][adc]["JP"]
        us = east_west_cfr["by_adc_region"][adc]["US"]
        eu = east_west_cfr["by_adc_region"][adc]["EU_CA"]
        jm = east_west_cfr["jp_vs_west_models"][adc]
        print(f"  {adc:9s}: JP(n={jp['n']}, HCP-Ser={jp['n_hcp_ser']}, ILD%={jp['ild_hcp_ser_share_pct']}, ILD-CFR={jp['ild_hcp_ser_cfr_pct']}%) | US(n={us['n']}, ILD%={us['ild_hcp_ser_share_pct']}, ILD-CFR={us['ild_hcp_ser_cfr_pct']}%) | EU/CA(n={eu['n']}, ILD%={eu['ild_hcp_ser_share_pct']}, ILD-CFR={eu['ild_hcp_ser_cfr_pct']}%)")
        print(f"             JP vs West aOR: ILD_rep={jm['jp_vs_west_ild_reporting_aOR']} | ILD_fatal={jm['jp_vs_west_ild_fatality_aOR']}")
    print("\n--- FAERS vs 11 Pivotal RCTs Calibration ---")
    print(" ", rct_calibration["spearman_faers_share_vs_rct_any"], rct_calibration["spearman_faers_share_vs_rct_sae"])
    print("\n--- Weibull TTO (Primary TTD) ---")
    for k, v in weibull_tto["primary_ttd"].items():
        if v:
            print(f"  {k:28s}: n={v['n']}, med={v['median_days']}d (IQR {v['iqr_q25']}-{v['iqr_q75']}), beta={v['beta']} ({v['beta_lo']}-{v['beta_hi']}) [{v['profile']}]")


if __name__ == "__main__":
    main()
