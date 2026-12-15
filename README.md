# Organ-Specific Toxicity Reporting Across Four Breast Cancer Antibody-Drug Conjugates and Regional Attribution of Fatal Interstitial Lung Disease: A Pharmacovigilance Study

Analysis scripts, figure-generation code, and aggregate summary outputs supporting the study above. All inputs derive exclusively from publicly available, de-identified datasets.

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/01b_fetch_faers_quarterly_onset.py`
- `code/02_analyze.py`
- `code/04_make_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/master_results.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
