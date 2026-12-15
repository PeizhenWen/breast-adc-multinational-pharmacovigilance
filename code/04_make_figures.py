#!/usr/bin/env python3
"""
Generate all 5 Main Figures (170.0 mm native vector PDFs + 300-DPI PNG previews)
and 2 Supplementary Figures (Figure_S1, Figure_S2) directly from frozen
_WORK/03_results/master_results.json and adc_case_level_tto.csv.gz.

Polished v2: zero overlaps, zero edge clipping, zero raw underscores, min font >= 6.0 pt.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = BASE_DIR / "figures/pdf"
ARCH_FIG_DIR = BASE_DIR / "figures/reach_pdf"
for d in (FIG_DIR, PREV_DIR, SUB_FIG_DIR, ARCH_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

M = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
TTO_DF = pd.read_csv(RES_DIR / "adc_case_level_tto.csv.gz")

W_MM = 170.0
W_IN = W_MM / 25.4  # exact 170.00 mm (481.89 pt)

plt.rcParams.update({
    "font.size": 7.2,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

COL = {
    "T-DXd": "#D55E00",
    "Dato-DXd": "#0072B2",
    "SG": "#009E73",
    "T-DM1": "#AA4499",
    "Eribulin": "#666666",
    "Trastuzumab_Taxane": "#999999",
    "JP": "#CC3311",
    "US": "#0077BB",
    "EU_CA": "#009988",
    "Pooled": "#222222",
    "HER2": "#D55E00",
    "DXd": "#0072B2",
    "INT": "#882255",
}

AX_LABELS = {
    "ILD": "ILD / Pneumonitis",
    "Cardiotox": "Cardiotoxicity",
    "Hepatotox": "Hepatotoxicity",
    "Neutropenia_Sepsis": "Neutropenia / Sepsis",
    "Stomatitis_Ocular": "Stomatitis / Ocular",
    "Fatal_All": "All-Cause Death",
    "Fatal_NonProg": "Non-Prog. Fatal",
    "Stomatitis_only": "Stomatitis Only",
    "Ocular_only": "Ocular / Keratitis",
    "Diarrhoea_Colitis": "Diarrhea / Colitis",
}


def _style_axes(fig):
    for ax in fig.axes:
        ax.grid(False)
        ax.set_facecolor("white")
        is_matrix = bool(getattr(ax, "images", None))
        if not is_matrix:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_minor_formatter(NullFormatter())
        for sp in ax.spines.values():
            sp.set_color("#000000")
        ax.tick_params(colors="#000000")
        ax.xaxis.label.set_color("#000000")
        ax.yaxis.label.set_color("#000000")
        ax.title.set_color("#000000")


def save_fig(fig, name, is_main=True):
    _style_axes(fig)
    pdf_main = FIG_DIR / f"{name}.pdf"
    fig.savefig(pdf_main, format="pdf")
    fig.savefig(PREV_DIR / f"{name}.png", format="png", dpi=300)
    if is_main:
        shutil.copy2(pdf_main, SUB_FIG_DIR / f"{name}.pdf")
        shutil.copy2(pdf_main, ARCH_FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  [SAVED] {name}.pdf (byte-synced) & previews/{name}.png", flush=True)


def draw_box(ax, x, y, w, h, text, fc="#F5F7FA", ec="#334E68", lw=0.8, fs=6.2, bold_first=False, bold_lines=1):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                         facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes)
    ax.add_patch(box)
    if bold_first and "\n" in text:
        parts = text.split("\n")
        hdr = "\n".join(parts[:bold_lines])
        body = "\n".join(parts[bold_lines:])
        hdr_y = y + h * (0.74 if bold_lines == 2 else 0.72)
        body_y = y + h * (0.27 if bold_lines == 2 else 0.31)
        ax.text(x + w / 2, hdr_y, hdr, transform=ax.transAxes,
                ha="center", va="center", fontsize=fs + 0.1, fontweight="bold", color="#102A43", linespacing=1.14)
        ax.text(x + w / 2, body_y, body, transform=ax.transAxes,
                ha="center", va="center", fontsize=max(6.0, fs - 0.1), color="#243B53", linespacing=1.18)
    else:
        ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes,
                ha="center", va="center", fontsize=fs, color="#102A43", linespacing=1.18)


def draw_arrow(ax, x1, y1, x2, y2, color="#334E68"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), xycoords=ax.transAxes, textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color=color, lw=0.85))


# ===========================================================================
# FIGURE 1: Cohort Curation Flowchart + 2x2 Target x Payload Design Matrix
# ===========================================================================
def report_share(exp, endpoint):
    # Only round at display precision. Two-decimal percentages can flip the last digit.
    row = M["table1_baseline"][exp]
    return 100.0 * row["axes_n"][endpoint] / row["n"]


def make_figure_1():
    fl = M["cohort_flow"]
    n_exp = fl["n_final_by_exp"]
    rct_n = sum(v["n_at_risk"] for v in M["rct_uspi"]["pooled_by_adc"].values())

    fig = plt.figure(figsize=(W_IN, 5.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.06, 1.0], wspace=0.07, left=0.015, right=0.985, top=0.93, bottom=0.02)

    # Panel A: Cohort Flow
    axA = fig.add_subplot(gs[0])
    axA.axis("off")
    axA.text(0.01, 1.025, "A  openFDA FAERS Cohort Curation (Through Q3 2026)",
             transform=axA.transAxes, fontsize=7.9, fontweight="bold", color="#102A43")

    draw_box(axA, 0.02, 0.85, 0.56, 0.12,
             f"Complete openFDA FAERS Extraction\nN = {fl['n_total_pulled']:,} raw reports (updated {fl['openfda_last_updated']})",
             fc="#EBF4FF", ec="#0072B2", bold_first=True, fs=6.2)
    draw_arrow(axA, 0.30, 0.84, 0.30, 0.79)

    draw_box(axA, 0.02, 0.67, 0.56, 0.11,
             f"Deduplication by Report ID\nN = {fl['n_after_exact_dedup']:,} distinct report IDs",
             fc="#F0F4F8", ec="#334E68", bold_first=True, fs=6.2)
    draw_box(axA, 0.63, 0.67, 0.35, 0.11,
             f"Exact Duplicates\nn = {fl['n_removed_exact_dup']:,} removed\n(overlapping searches)",
             fc="#FFF5F5", ec="#C53030", fs=6.1)
    draw_arrow(axA, 0.59, 0.725, 0.625, 0.725, "#C53030")
    draw_arrow(axA, 0.30, 0.66, 0.30, 0.61)

    n_after_clin = fl["n_final_analytic"] + fl["n_removed_fuzzy_dup"]
    draw_box(axA, 0.02, 0.45, 0.56, 0.15,
             f"Indication, Suspect Drug &\nMedication-Error Exclusions\nN = {n_after_clin:,} mutually exclusive\nbreast-cancer clinical AE reports",
             fc="#F0F4F8", ec="#334E68", bold_first=True, bold_lines=2, fs=6.2)
    draw_box(axA, 0.63, 0.40, 0.35, 0.23,
             f"Excluded (n = {fl['n_after_exact_dedup'] - n_after_clin:,}):\n"
             f"• No eligible suspect: {fl['n_removed_no_target_ps']:,}\n"
             f"• Failed breast criterion: {fl['n_removed_non_breast_ind']:,}\n"
             f"  (Dato-DXd: {fl['dato_non_breast_excluded']:,})\n"
             f"• Multiple suspect ADCs: {fl['n_removed_multi_adc_ps']:,}\n"
             f"• Medication-error only: {fl['n_removed_mederr_only']:,}",
             fc="#FFF5F5", ec="#C53030", fs=6.0)
    draw_arrow(axA, 0.59, 0.525, 0.625, 0.525, "#C53030")
    draw_arrow(axA, 0.30, 0.44, 0.30, 0.38)

    draw_box(axA, 0.02, 0.24, 0.56, 0.13,
             f"Final Analytic Cohort (Post-Fuzzy)\nN = {fl['n_final_analytic']:,} unique breast cancer reports",
             fc="#E6FFFA", ec="#009E73", lw=1.1, bold_first=True, fs=6.2)
    draw_box(axA, 0.63, 0.25, 0.35, 0.11,
             f"Fuzzy Duplicates\nn = {fl['n_removed_fuzzy_dup']:,} removed\n(demo + date + PTs)",
             fc="#FFF5F5", ec="#C53030", fs=6.0)
    draw_arrow(axA, 0.59, 0.305, 0.625, 0.305, "#C53030")
    draw_arrow(axA, 0.22, 0.23, 0.22, 0.18)
    draw_arrow(axA, 0.46, 0.23, 0.72, 0.18)

    draw_box(axA, 0.02, 0.01, 0.46, 0.16,
             f"Four Breast ADCs (n = {fl['n_final_4adcs']:,})\n"
             f"T-DXd {n_exp['T-DXd']:,} | T-DM1 {n_exp['T-DM1']:,}\n"
             f"SG {n_exp['SG']:,} | Dato-DXd {n_exp['Dato-DXd']:,}",
             fc="#FFF4E6", ec="#D55E00", lw=1.0, bold_first=True, fs=6.1)
    draw_box(axA, 0.52, 0.01, 0.46, 0.16,
             f"Non-ADC Comparators (n = {fl['n_final_non_adc']:,})\n"
             f"Trast. + Taxane: {n_exp['Trastuzumab_Taxane']:,}\n"
             f"Eribulin: {n_exp['Eribulin']:,}",
             fc="#F1F5F9", ec="#475569", lw=1.0, bold_first=True, fs=6.1)

    # Panel B: 2x2 Target x Payload Matrix + Validation Stack
    axB = fig.add_subplot(gs[1])
    axB.axis("off")
    axB.text(0.01, 1.025, "B  2×2 Target × Payload Matrix & Validation Architecture",
             transform=axB.transAxes, fontsize=7.9, fontweight="bold", color="#102A43")

    axB.text(0.37, 0.945, "DXd Payload\n(Topoisomerase-I)", transform=axB.transAxes, ha="center", va="center",
             fontsize=6.5, fontweight="bold", color="#0072B2")
    axB.text(0.79, 0.945, "Non-DXd Payload\n(DM1 / SN-38)", transform=axB.transAxes, ha="center", va="center",
             fontsize=6.5, fontweight="bold", color="#334E68")
    axB.text(0.075, 0.77, "HER2\nTarget", transform=axB.transAxes, ha="center", va="center",
             fontsize=6.8, fontweight="bold", color="#D55E00")
    axB.text(0.075, 0.53, "TROP2\nTarget", transform=axB.transAxes, ha="center", va="center",
             fontsize=6.8, fontweight="bold", color="#009E73")

    draw_box(axB, 0.17, 0.67, 0.39, 0.21,
             f"T-DXd (HER2 × DXd)\nn = {n_exp['T-DXd']:,} | DAR ~8\nILD/Pneumonitis (14.2%)\nNon-Prog. Fatal (18.1%)",
             fc="#FFF1E6", ec=COL["T-DXd"], lw=1.1, bold_first=True, fs=6.1)
    draw_box(axB, 0.59, 0.67, 0.39, 0.21,
             f"T-DM1 (HER2 × DM1)\nn = {n_exp['T-DM1']:,} | DAR ~3.5\nHepatotoxicity ({report_share('T-DM1', 'Hepatotox'):.1f}%)\nCardiotoxicity ({report_share('T-DM1', 'Cardiotox'):.1f}%)",
             fc="#FBF0F8", ec=COL["T-DM1"], lw=1.1, bold_first=True, fs=6.1)
    draw_box(axB, 0.17, 0.43, 0.39, 0.21,
             f"Dato-DXd (TROP2 × DXd)\nn = {n_exp['Dato-DXd']:,} | DAR ~4\nStomatitis/Ocular (31.9%)\nNon-Prog. Fatal (4.9%)",
             fc="#EBF5FF", ec=COL["Dato-DXd"], lw=1.1, bold_first=True, fs=6.1)
    draw_box(axB, 0.59, 0.43, 0.39, 0.21,
             f"SG (TROP2 × SN-38)\nn = {n_exp['SG']:,} | DAR ~7.6\nNeutropenia/Sepsis (29.0%)\nDiarrhea/Colitis (18.4%)",
             fc="#E6FAF5", ec=COL["SG"], lw=1.1, bold_first=True, fs=6.1)

    draw_box(axB, 0.02, 0.22, 0.96, 0.17,
             "Six-Axis De-Confounding & Bias Controls\n"
             "1. Breast indication on suspect drug  •  2. Up to 24 months after launch\n"
             "3. Exclude high-risk concomitants  •  4. HCP reports only\n"
             "5. Full covariate adjustment  •  6. Remove competing events",
             fc="#F8FAFC", ec="#475569", lw=0.85, bold_first=True, fs=6.0)
    draw_box(axB, 0.02, 0.01, 0.46, 0.17,
             "Multi-Regional FAERS\nJapan vs US vs Europe/CA\nReaction-Linked ILD Fatality\nRandom-Effects Meta-Analysis",
             fc="#FEF3C7", ec="#B45309", lw=0.85, bold_first=True, fs=6.0)
    draw_box(axB, 0.52, 0.01, 0.46, 0.17,
             f"Trial & USPI Calibration\n11 Pivotal Trials (10 RCTs)\nN = {rct_n:,} Trial Patients\n5 FDA USPI Safety Labels",
             fc="#EDE9FE", ec="#6D28D9", lw=0.85, bold_first=True, fs=6.0)

    save_fig(fig, "Figure_1", is_main=True)


# ===========================================================================
# FIGURE 2: Organ-Toxicity Fingerprint Heatmap + 2x2 Factorial Forest Plot
# ===========================================================================
def make_figure_2():
    fig = plt.figure(figsize=(W_IN, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.10, left=0.17, right=0.98, top=0.90, bottom=0.20)

    axes_order = ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_Ocular", "Fatal_All", "Fatal_NonProg"]
    exps_order = ["T-DXd", "Dato-DXd", "SG", "T-DM1", "Eribulin", "Trastuzumab_Taxane"]

    # Panel A: Heatmap
    axA = fig.add_subplot(gs[0])
    mat_pct = np.zeros((len(axes_order), len(exps_order)))
    for i, axk in enumerate(axes_order):
        for j, exp in enumerate(exps_order):
            mat_pct[i, j] = report_share(exp, axk)
    row_max = np.maximum(mat_pct.max(axis=1, keepdims=True), 1.0)
    mat_norm = mat_pct / row_max

    im = axA.imshow(mat_norm, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.05)
    axA.set_xticks(range(len(exps_order)))
    axA.set_xticklabels(["T-DXd", "Dato-\nDXd", "SG", "T-DM1", "Eribulin", "Trast.+\nTaxane"], fontsize=6.5)
    axA.set_yticks(range(len(axes_order)))
    axA.set_yticklabels([AX_LABELS[a] for a in axes_order], fontsize=6.9)
    axA.axvline(3.5, color="#102A43", lw=1.2, ls="--")
    axA.set_title("A  Reporting Share (%) & aROR\n    (vs Non-ADC Comparator)", loc="left", fontsize=7.8, pad=8)

    for i, axk in enumerate(axes_order):
        for j, exp in enumerate(exps_order):
            pct = mat_pct[i, j]
            txt_col = "white" if mat_norm[i, j] > 0.62 else "#102A43"
            if j < 4:
                ent = M["primary_vs_nonadc"][exp][axk]
                aror = ent["aror"]
                qv = ent.get("q_cal")
                star = "*" if (isinstance(qv, (int, float)) and qv < 0.05 and aror > 1.0) else ("†" if (ent["aror_lo"] > 1.0 and ent["p_raw"] < 0.05) else "")
                if star == "*" and ent["p_cal_boot_p975"] >= 0.05:
                    star = "‡"
                cell_txt = f"{pct:.1f}%\n({aror:.2f}{star})"
            else:
                cell_txt = f"{pct:.1f}%\n(Ref)"
            axA.text(j, i, cell_txt, ha="center", va="center", fontsize=6.2, color=txt_col,
                     fontweight="bold" if (j < 4 and mat_norm[i, j] > 0.55) else "normal")

    cax = fig.add_axes([0.17, 0.088, 0.42, 0.018])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Row-Normalized Reporting Intensity", fontsize=6.2, labelpad=2)
    cbar.ax.tick_params(labelsize=6.1)
    fig.text(0.015, 0.010, "For aROR > 1, * and ‡ mark plug-in q < 0.05 with bootstrap 97.5th-percentile P < 0.05 and ≥ 0.05, respectively. † Nominal P < 0.05 only.",
             fontsize=6.0, color="#000000")

    # Panel B: 2x2 Factorial Forest Plot (aligned 1-to-1 with Panel A rows; shared y-labels!)
    axB = fig.add_subplot(gs[1])
    y_base = np.arange(len(axes_order))  # top-to-bottom matching imshow!
    axB.set_ylim(len(axes_order) - 0.5, -0.5)
    offsets = {"HER2": -0.22, "DXd": 0.0, "INT": 0.22}

    axB.axvline(1.0, color="#64748B", lw=0.9, ls="--", zorder=1)
    for idx, axk in enumerate(axes_order):
        yb = y_base[idx]
        if idx % 2 == 1:
            axB.axhspan(yb - 0.48, yb + 0.48, color="#F8FAFC", zorder=0)
        f = M["factorial_2x2"][axk]["interaction_model"]
        terms = [
            ("HER2", f["HER2_given_nonDXd"], "o", COL["HER2"]),
            ("DXd", f["DXd_given_TROP2"], "s", COL["DXd"]),
            ("INT", f["HER2_x_DXd_interaction"], "D", COL["INT"]),
        ]
        for tname, td, mk, col in terms:
            if not td:
                continue
            yp = yb + offsets[tname]
            or_v = td["or"]
            lo_v = td["lo"]
            hi_v = td["hi"]
            axB.plot([lo_v, hi_v], [yp, yp], color=col, lw=1.2, zorder=3)
            axB.scatter([or_v], [yp], color=col, marker=mk, s=22, zorder=4, edgecolors="white", linewidths=0.4)
            if tname == "INT" and td["p"] < 0.001:
                lbl = f"Int={td['or']:.2f}"
                if or_v > 10:
                    axB.text(lo_v * 0.86, yp, lbl, fontsize=6.1, color=col, ha="right", va="center", fontweight="bold")
                elif or_v < 0.08:
                    axB.text(hi_v * 1.30, yp, lbl, fontsize=6.1, color=col, ha="left", va="center", fontweight="bold")
                else:
                    axB.text(hi_v * 1.15, yp, lbl, fontsize=6.1, color=col, ha="left", va="center", fontweight="bold")

    axB.set_xscale("log")
    axB.set_xlim(0.007, 80.0)
    axB.set_xticks([0.01, 0.05, 0.2, 1, 5, 20, 60])
    axB.set_xticklabels(["0.01", "0.05", "0.2", "1", "5", "20", "60"], fontsize=6.4)
    axB.set_yticks(y_base)
    axB.set_yticklabels([])
    axB.set_xlabel("Adjusted OR (95% CI, log scale)", fontsize=7.0)
    axB.set_title("B  Saturated 4-Drug Factorial Model\n    (n = 20,463 breast ADC reports)", loc="left", fontsize=7.8, pad=8)

    handles = [
        plt.Line2D([0], [0], marker="o", color=COL["HER2"], lw=1.2, ms=4.5, label="HER2 vs TROP2 (non-DXd: T-DM1 vs SG)"),
        plt.Line2D([0], [0], marker="s", color=COL["DXd"], lw=1.2, ms=4.3, label="DXd vs Non-DXd (TROP2: Dato-DXd vs SG)"),
        plt.Line2D([0], [0], marker="D", color=COL["INT"], lw=1.2, ms=4.3, label="Interaction: HER2 × DXd (ratio of ORs)"),
    ]
    axB.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.11), ncol=1, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=6.0, labelspacing=0.22, borderpad=0.25)
    axB.grid(False)

    save_fig(fig, "Figure_2", is_main=True)


# ===========================================================================
# FIGURE 3: 6-Axis De-Confounding + Empirical Null Calibration + 32-Spec Multiverse
# ===========================================================================
def make_figure_3():
    fig = plt.figure(figsize=(W_IN, 5.45))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.10, 1.0],
                           wspace=0.28, hspace=0.40, left=0.12, right=0.98, top=0.93, bottom=0.09)

    # Panel A: 6-Axis De-Confounding
    axA = fig.add_subplot(gs[0, 0])
    axis_keys = [
        ("Axis0_Crude_ROR", "Crude"),
        ("Axis1_PS_Breast_Strict", "Suspect\nindication"),
        ("Axis2_Launch24m_Weber_4ADC", "Weber\n≤24m"),
        ("Axis3_No_Concom_Anthra_ICI_RT", "No-\nConc."),
        ("Axis4_HCP_Only", "HCP\nOnly"),
        ("Axis5_Full_Adjusted", "Full\nAdj."),
        ("Axis6_Competition_Masking_Removed", "Mask.\nRem."),
    ]
    sigs_A = [
        ("Dato-DXd_Stomatitis_Ocular", "Dato-DXd: Stom./Ocular", COL["Dato-DXd"], "s"),
        ("T-DXd_ILD", "T-DXd: ILD/Pneumonitis", COL["T-DXd"], "o"),
        ("T-DM1_Hepatotox", "T-DM1: Hepatotoxicity", COL["T-DM1"], "^"),
        ("SG_Neutropenia_Sepsis", "SG: Neutropenia/Sepsis", COL["SG"], "D"),
        ("Dato-DXd_ILD", "Dato-DXd: ILD (Breast)", "#64748B", "v"),
    ]
    x_pos = np.arange(len(axis_keys))
    axA.axhline(1.0, color="#64748B", lw=0.8, ls="--")
    for sname, lbl, col, mk in sigs_A:
        ys, los, his = [], [], []
        for ak, _ in axis_keys:
            d = M["scorecard_6axis"][sname][ak]
            ys.append(d["or"] if d else np.nan)
            los.append(d["lo"] if d else np.nan)
            his.append(d["hi"] if d else np.nan)
        axA.plot(x_pos, ys, color=col, lw=1.25, marker=mk, ms=4.0, label=lbl)
        axA.fill_between(x_pos, los, his, color=col, alpha=0.10)
    axA.set_yscale("log")
    axA.set_ylim(0.15, 110.0)
    axA.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
    axA.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32", "64"], fontsize=6.4)
    axA.set_xticks(x_pos)
    axA.set_xticklabels([k[1] for k in axis_keys], fontsize=6.2)
    axA.set_ylabel("Reporting odds ratio (95% CI, log scale)", fontsize=7.0)
    axA.set_title("A  Six-Axis De-Confounding Scorecard", loc="left", fontsize=7.8, pad=6)
    axA.legend(loc="upper right", ncol=1, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", handlelength=1.4, borderpad=0.25, labelspacing=0.20)
    axA.grid(False)

    # Panel B: Empirical Null Calibration (Identically adjusted informative controls!)
    axB = fig.add_subplot(gs[0, 1])
    nc_tdxd = M["negative_control_details"]["T-DXd"]
    nc_sg = M["negative_control_details"]["SG"]
    xs_nc = [r["log_ror"] for r in nc_tdxd if r.get("informative_adjusted")] + [r["log_ror"] for r in nc_sg if r.get("informative_adjusted")]
    ys_nc = [r["se"] for r in nc_tdxd if r.get("informative_adjusted")] + [r["se"] for r in nc_sg if r.get("informative_adjusted")]
    axB.scatter(xs_nc, ys_nc, color="#94A3B8", s=15, alpha=0.75, label="Negative Controls (T-DXd & SG)", zorder=2, edgecolors="#475569", linewidths=0.35)

    mu0 = M["empirical_null_vs_nonadc"]["T-DXd"]["mu_raw"]
    sig0 = M["empirical_null_vs_nonadc"]["T-DXd"]["sigma_raw"]
    se_grid = np.linspace(0.01, 1.35, 100)
    axB.fill_betweenx(se_grid, mu0 - 1.96 * np.sqrt(se_grid ** 2 + sig0 ** 2),
                      mu0 + 1.96 * np.sqrt(se_grid ** 2 + sig0 ** 2),
                      color="#E2E8F0", alpha=0.55, zorder=1, label="T-DXd Empirical Null (95%)")
    axB.axvline(0.0, color="#64748B", lw=0.8, ls="--", zorder=1)
    axB.axvline(mu0, color="#475569", lw=0.8, ls=":", zorder=2)

    # Cleanly staggered label target coordinates in open white space (zero collisions)
    pos_pts = [
        ("Dato-DXd", "Stomatitis_Ocular", "Dato Stom./Oc.", (2.50, 0.265)),
        ("T-DXd", "Fatal_NonProg", "T-DXd non-prog.", (2.18, 0.53)),
        ("SG", "Fatal_NonProg", "SG non-prog.", (1.40, 0.72)),
        ("T-DXd", "ILD", "T-DXd ILD", (0.72, 0.43)),
        ("T-DM1", "Hepatotox", "T-DM1 Hep.", (0.43, 0.24)),
        ("SG", "Neutropenia_Sepsis", "SG Neut./Sep.", (-1.38, 0.14)),
    ]
    for adc, axk, lbl, (tx, ty) in pos_pts:
        e = M["primary_vs_nonadc"][adc][axk]
        lx, ly = e["log_aror"], e["se_aror"]
        qv = e.get("q_cal")
        mk = "*" if isinstance(qv, (int, float)) and qv < 0.05 else "o"
        # Near-coincident signals are 1.26 pt apart. Mark their exact coordinates
        # with small points and attach significance symbols to the labels.
        if mk == "*":
            lbl += "*" if e["p_cal_boot_p975"] < 0.05 else "‡"
            axB.scatter([lx], [ly], color=COL[adc], marker="o", s=1.12, zorder=5, linewidths=0)
        else:
            axB.scatter([lx], [ly], color=COL[adc], marker=mk, s=26, zorder=5, edgecolors="#102A43", linewidths=0.45)
        axB.annotate(lbl, xy=(lx, ly), xytext=(tx, ty), textcoords="data",
                     fontsize=6.1, fontweight="bold", color=COL[adc], ha="center", va="center",
                     arrowprops=dict(arrowstyle="-", color=COL[adc], lw=0.55, shrinkA=1, shrinkB=0.5))

    axB.set_xlim(-2.35, 3.10)
    axB.set_ylim(0.0, 1.58)
    axB.set_xlabel("Log Reporting Odds Ratio", fontsize=7.0)
    axB.set_ylabel("Standard Error of Log ROR", fontsize=7.0)
    axB.set_title("B  Empirical Null Calibration (Schuemie MLE)", loc="left", fontsize=7.8, pad=6)
    axB.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axB.grid(False)

    # Panel C: 32-Specification Multiverse
    axC = fig.add_subplot(gs[1, :])
    mv_order = [
        ("Dato-DXd_Stomatitis_Ocular", "Dato-DXd:\nStom./Ocular", COL["Dato-DXd"]),
        ("T-DXd_ILD", "T-DXd:\nILD/Pneum.", COL["T-DXd"]),
        ("T-DM1_Hepatotox", "T-DM1:\nHepatotox.", COL["T-DM1"]),
        ("SG_Neutropenia_Sepsis", "SG:\nNeut./Sepsis", COL["SG"]),
        ("T-DM1_Cardiotox", "T-DM1:\nCardiotox.", COL["T-DM1"]),
        ("Dato-DXd_ILD", "Dato-DXd:\nILD (Breast)", "#64748B"),
    ]
    axC.axvline(1.0, color="#475569", lw=1.0, ls="--", zorder=1)
    y_mv = np.arange(len(mv_order))[::-1]

    for idx, (sname, lbl, col) in enumerate(mv_order):
        mv = M["multiverse_32"][sname]
        yb = y_mv[idx]
        if idx % 2 == 1:
            axC.axhspan(yb - 0.45, yb + 0.45, color="#F8FAFC", zorder=0)
        ors_other = [sp["or"] for sp in mv["specs"] if sp["comp"] == "OtherADCs"]
        ors_non = [sp["or"] for sp in mv["specs"] if sp["comp"] == "NonADC"]
        jit1 = np.linspace(-0.12, 0.12, len(ors_other))
        jit2 = np.linspace(-0.12, 0.12, len(ors_non))
        axC.scatter(ors_other, yb + 0.15 + jit1 * 0.45, color=col, marker="o", s=15, alpha=0.85,
                    edgecolors="white", linewidths=0.3, zorder=3, label="vs Other 3 ADCs (16 specs)" if idx == 0 else None)
        axC.scatter(ors_non, yb - 0.15 + jit2 * 0.45, color=col, marker="^", s=16, alpha=0.55,
                    edgecolors="#102A43", linewidths=0.3, zorder=3, label="vs Non-ADC Breast Comp. (16 specs)" if idx == 0 else None)
        axC.plot([mv["iqr_q25"], mv["iqr_q75"]], [yb, yb], color="#102A43", lw=2.1, zorder=4)
        axC.scatter([mv["median_or"]], [yb], color="#102A43", marker="|", s=75, lw=1.8, zorder=5)
        ann = f"Med {mv['median_or']:.2f} | ADC {mv['n_sig_other_adcs']}/16, Non-ADC {mv['n_sig_nonadc']}/16"
        axC.text(48.0, yb, ann, va="center", ha="left", fontsize=6.3, color="#102A43",
                 fontweight="bold" if mv["n_sig_pos"] == 32 else "normal")

    axC.set_xscale("log")
    axC.set_xlim(0.22, 560.0)
    axC.set_ylim(-1.15, 5.55)
    axC.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16, 32])
    axC.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32"], fontsize=6.6)
    axC.set_yticks(y_mv)
    axC.set_yticklabels([x[1] for x in mv_order], fontsize=6.7)
    axC.set_xlabel("Adjusted Reporting Odds Ratio Across All 32 Specifications (log scale)", fontsize=7.0)
    axC.set_title("C  32-Specification Sensitivity Analysis (Comparator × Reporter × Concomitants × Exclusions × Era)",
                  loc="left", fontsize=7.8, pad=6)
    axC.legend(loc="lower center", bbox_to_anchor=(0.42, 0.015), ncol=2, fontsize=6.1, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.22)
    axC.grid(False)

    save_fig(fig, "Figure_3", is_main=True)


# ===========================================================================
# FIGURE 4: Weibull Time-to-Event (Primary Multi-Cycle Exposure Span) & Regional TTD
# ===========================================================================
def make_figure_4():
    fig = plt.figure(figsize=(W_IN, 5.15))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.05, 1.0],
                           wspace=0.52, hspace=0.38, left=0.09, right=0.98, top=0.92, bottom=0.09)

    # Panel A: Cumulative Incidence Curves
    axA = fig.add_subplot(gs[0, 0])
    curves = [
        ("SG", "ax_Neutropenia_Sepsis", "SG_Neutropenia_Sepsis", "SG Neut./Sep. (43 d)", COL["SG"], "-"),
        ("T-DXd", "ax_ILD", "T-DXd_ILD", "T-DXd ILD (126 d)", COL["T-DXd"], "-"),
        ("Dato-DXd", "ax_Stomatitis_Ocular", "Dato-DXd_Stomatitis_Ocular", "Dato Stom./Oc. (125 d)", COL["Dato-DXd"], "-"),
        ("T-DXd", "ax_Cardiotox", "T-DXd_Cardiotox", "T-DXd Cardio. (129 d)", "#E69F00", "--"),
        ("T-DM1", "ax_Hepatotox", "T-DM1_Hepatotox", "T-DM1 Hepato. (202 d)", COL["T-DM1"], "-"),
    ]
    t_grid = np.linspace(0.5, 365, 250)
    for exp, col_ax, wkey, lbl, col, ls in curves:
        arr = TTO_DF.loc[(TTO_DF["exp"] == exp) & (TTO_DF[col_ax] == 1), "ttd_days"].dropna().values
        arr = arr[(arr >= 1) & (arr <= 1825)]
        if len(arr) < 10:
            continue
        xs = np.sort(arr)
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100.0
        axA.step(xs[xs <= 365], ys[xs <= 365], where="post", color=col, lw=0.9, alpha=0.42)
        wb = M["weibull_tto"]["primary_ttd"][wkey]
        cdf_fit = (1.0 - np.exp(-((t_grid / wb["alpha"]) ** wb["beta"]))) * 100.0
        axA.plot(t_grid, cdf_fit, color=col, lw=1.45, ls=ls, label=lbl)

    axA.axhline(50, color="#94A3B8", lw=0.7, ls=":")
    axA.set_xlim(0, 365)
    axA.set_ylim(0, 102)
    axA.set_xlabel("Multi-Cycle Exposure Span (Days)", fontsize=7.0)
    axA.set_ylabel("Cumulative Proportion (%)", fontsize=7.0)
    axA.set_title("A  Multi-Cycle Exposure Span (Dated Reports)", loc="left", fontsize=7.8, pad=6)
    axA.legend(loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", handlelength=1.4, labelspacing=0.22, borderpad=0.25)
    axA.grid(False)

    # Panel B: Weibull Shape Parameter beta Forest Plot (concise non-colliding labels!)
    axB = fig.add_subplot(gs[:, 1])
    w_items = [
        ("SG_Neutropenia_Sepsis", "SG: Neut./Sepsis", COL["SG"]),
        ("T-DXd_Neutropenia_Sepsis", "T-DXd: Neut./Sepsis", COL["T-DXd"]),
        ("T-DM1_Hepatotox", "T-DM1: Hepatotox.", COL["T-DM1"]),
        ("T-DM1_Neutropenia_Sepsis", "T-DM1: Neut./Sepsis", COL["T-DM1"]),
        ("T-DM1_Cardiotox", "T-DM1: Cardiotox.", COL["T-DM1"]),
        ("T-DXd_Hepatotox", "T-DXd: Hepatotox.", COL["T-DXd"]),
        ("T-DM1_ILD", "T-DM1: ILD/Pneum.", COL["T-DM1"]),
        ("T-DXd_ILD", "T-DXd: ILD/Pneum.", COL["T-DXd"]),
        ("Dato-DXd_Stomatitis_Ocular", "Dato: Stom./Ocular", COL["Dato-DXd"]),
        ("T-DM1_Stomatitis_Ocular", "T-DM1: Stom./Ocular", COL["T-DM1"]),
        ("T-DXd_Cardiotox", "T-DXd: Cardiotox.", COL["T-DXd"]),
    ]
    axB.axvspan(0.46, 1.0, color="#ECFDF5", alpha=0.55, zorder=0)
    axB.axvspan(1.0, 1.70, color="#FEF2F2", alpha=0.50, zorder=0)
    axB.axvline(1.0, color="#334E68", lw=1.0, ls="--", zorder=1)

    y_w = np.arange(len(w_items))
    for i, (wk, lbl, col) in enumerate(w_items):
        wb = M["weibull_tto"]["primary_ttd"][wk]
        axB.plot([wb["beta_lo"], wb["beta_hi"]], [i, i], color=col, lw=1.45, zorder=3)
        axB.scatter([wb["beta"]], [i], color=col, s=26, zorder=4, edgecolors="white", linewidths=0.45)
        axB.text(1.73, i, f"β={wb['beta']:.2f} | {wb['median_days']:g}d (n={wb['n']})",
                 va="center", ha="left", fontsize=6.1, color="#102A43")

    axB.set_xlim(0.46, 2.68)
    axB.set_ylim(-0.7, len(w_items) + 0.1)
    axB.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    axB.set_yticks(y_w)
    axB.set_yticklabels([x[1] for x in w_items], fontsize=6.5)
    axB.set_xlabel("Weibull Shape β (95% Bootstrap CI)", fontsize=7.0)
    axB.set_title("B  Weibull Shape Parameter β (Dated Spans)", loc="left", fontsize=7.8, pad=6)
    axB.text(0.72, len(w_items) - 0.15, "β < 1", ha="center", va="center", fontsize=6.2, color="#047857", fontweight="bold")
    axB.text(1.35, 0.15, "β > 1", ha="center", va="center", fontsize=6.2, color="#B91C1C", fontweight="bold")
    axB.grid(False)

    # Panel C: East vs West T-DXd ILD Exposure Span
    axC = fig.add_subplot(gs[1, 0])
    sub_ild = TTO_DF[(TTO_DF["exp"] == "T-DXd") & (TTO_DF["ax_ILD"] == 1)]
    jp_arr = sub_ild.loc[sub_ild["region"] == "JP", "ttd_days"].dropna().values
    ws_arr = sub_ild.loc[sub_ild["region"].isin(["US", "EU_CA"]), "ttd_days"].dropna().values
    jp_wb = M["weibull_tto"]["tdxd_ild_by_region"]["JP_ttd"]
    ws_wb = M["weibull_tto"]["tdxd_ild_by_region"]["West_ttd"]

    clk = M["weibull_tto"]["clock"]
    for arr, wb, lbl, col in [
        (jp_arr, jp_wb, f"Japan ({clk['tdxd_ild_ttd_jp']['pct']:.1f}% dated, med {jp_wb['median_days']:.1f} d)", COL["JP"]),
        (ws_arr, ws_wb, f"West ({clk['tdxd_ild_ttd_west']['pct']:.1f}% dated, med {ws_wb['median_days']:.1f} d)", COL["US"]),
    ]:
        xs = np.sort(arr[(arr >= 1) & (arr <= 1825)])
        ys = np.arange(1, len(xs) + 1) / len(xs) * 100.0
        axC.step(xs[xs <= 500], ys[xs <= 500], where="post", color=col, lw=1.0, alpha=0.48)
        tg = np.linspace(1, 500, 200)
        cdf_f = (1.0 - np.exp(-((tg / wb["alpha"]) ** wb["beta"]))) * 100.0
        axC.plot(tg, cdf_f, color=col, lw=1.55, label=lbl)

    _, p_mw = stats.mannwhitneyu(jp_arr[(jp_arr >= 1) & (jp_arr <= 1825)], ws_arr[(ws_arr >= 1) & (ws_arr <= 1825)], alternative="two-sided")
    axC.axhline(50, color="#94A3B8", lw=0.7, ls=":")
    axC.text(0.97, 0.05, "Dated subset only (selection-limited)\n" + (f"Mann–Whitney P = {p_mw:.3f}" if p_mw >= 0.001 else "Mann–Whitney P < 0.001"),
             transform=axC.transAxes, ha="right", va="bottom", fontsize=6.0, color="#000000")
    axC.set_xlim(0, 500)
    axC.set_ylim(0, 102)
    axC.set_xlabel("T-DXd exposure span (TTD, days)", fontsize=7.0)
    axC.set_ylabel("Cumulative Proportion (%)", fontsize=7.0)
    axC.set_title("C  Regional T-DXd ILD Exposure Span", loc="left", fontsize=7.8, pad=6)
    axC.legend(loc="lower right", bbox_to_anchor=(1.0, 0.21), fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axC.grid(False)

    save_fig(fig, "Figure_4", is_main=True)


# ===========================================================================
# FIGURE 5: Multi-Regional Replication + East-West CFR De-Confounding + RCT Calibration
# ===========================================================================
def make_figure_5():
    fig = plt.figure(figsize=(W_IN, 5.65))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.05], width_ratios=[1.04, 1.0],
                           wspace=0.33, hspace=0.45, left=0.16, right=0.98, top=0.93, bottom=0.09)

    # Panel A: Tri-Regional Random-Effects Replication (legend neatly placed in top band above rows!)
    axA = fig.add_subplot(gs[0, 0])
    rep_sigs = [
        ("Dato-DXd_Stomatitis_Ocular", "Dato-DXd\nStom./Ocular"),
        ("T-DXd_ILD", "T-DXd\nILD/Pneum."),
        ("T-DM1_Hepatotox", "T-DM1\nHepatotox."),
        ("SG_Neutropenia_Sepsis", "SG\nNeut./Sepsis"),
    ]
    y_pos = np.arange(len(rep_sigs))[::-1]
    reg_cfg = [("JP", 0.24, "o", COL["JP"], "Japan"),
               ("US", 0.08, "s", COL["US"], "US"),
               ("EU_CA", -0.08, "^", COL["EU_CA"], "EU/CA"),
               ("META", -0.26, "D", COL["Pooled"], "Pooled RE")]
    axA.axvline(1.0, color="#64748B", lw=0.9, ls="--", zorder=1)
    for idx, (sname, lbl) in enumerate(rep_sigs):
        yb = y_pos[idx]
        if idx % 2 == 1:
            axA.axhspan(yb - 0.46, yb + 0.46, color="#F8FAFC", zorder=0)
        rr = M["regional_replication"][sname]
        for rk, dy, mk, col, rlbl in reg_cfg:
            if rk == "META":
                d = rr["random_effects_meta"]
                if not d:
                    continue
                val, lo, hi = d["or"], d["lo"], d["hi"]
                sz = 24
            else:
                d = rr["by_region"].get(rk)
                if not d or d.get("skipped"):
                    continue
                val, lo, hi = d["aror"], d["lo"], d["hi"]
                sz = 19
            axA.plot([lo, hi], [yb + dy, yb + dy], color=col, lw=1.2 if rk != "META" else 1.5, zorder=3)
            axA.scatter([val], [yb + dy], color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.4,
                        label=rlbl if idx == 1 else None)
        meta = rr["random_effects_meta"]
        axA.text(22.0, yb - 0.02, f"{meta['or']:.2f}\n(I²={meta['i2']:.0f}%)", va="center", ha="left", fontsize=6.1, color="#000000")

    axA.set_xscale("log")
    axA.set_xlim(0.015, 48.0)
    axA.set_ylim(-0.60, 4.15)
    axA.set_xticks([0.1, 1, 2, 4, 8, 16])
    axA.set_xticklabels(["0.1", "1", "2", "4", "8", "16"], fontsize=6.5)
    axA.set_yticks(y_pos)
    axA.set_yticklabels([x[1] for x in rep_sigs], fontsize=6.6)
    axA.set_xlabel("Regional & Pooled aROR (95% CI, log)", fontsize=6.9)
    axA.set_title("A  Multi-Regional Signal Replication", loc="left", fontsize=7.8, pad=6)
    axA.legend(loc="upper center", ncol=4, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               handletextpad=0.25, columnspacing=0.65, borderpad=0.25)
    axA.grid(False)

    # Panel B: East-vs-West HCP-Serious ILD CFR
    axB = fig.add_subplot(gs[0, 1])
    adcs_b = ["T-DXd", "Dato-DXd", "SG", "T-DM1"]
    x_b = np.arange(len(adcs_b))
    w_b = 0.265
    step_b = 0.275
    ew = M["east_west_cfr"]["by_adc_region"]
    def linked_percent(adc, region):
        rec = ew[adc][region]
        return 100 * rec["ild_hcp_reaction_linked_death_n"] / rec["ild_hcp_ser_n"]

    jp_ild, us_ild, eu_ild = ([linked_percent(a, region) for a in adcs_b]
                              for region in ("JP", "US", "EU_CA"))
    jp_non = [ew[a]["JP"]["nonild_hcp_ser_cfr_pct"] or 0 for a in adcs_b]

    b1 = axB.bar(x_b - step_b, jp_ild, width=w_b, color=COL["JP"], label="Japan: ILD-linked death", edgecolor="white", lw=0.6)
    b2 = axB.bar(x_b, us_ild, width=w_b, color=COL["US"], label="US: ILD-linked death", edgecolor="white", lw=0.6)
    b3 = axB.bar(x_b + step_b, eu_ild, width=w_b, color=COL["EU_CA"], label="EU/CA: ILD-linked death", edgecolor="white", lw=0.6)
    axB.scatter(x_b - step_b, jp_non, color="#102A43", marker="_", s=115, lw=1.9, zorder=5, label="Japan Non-ILD Serious CFR")

    bar_cols = [COL["JP"], COL["US"], COL["EU_CA"]]
    for grp_idx, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            xc = bar.get_x() + bar.get_width() / 2
            if h <= 0:
                axB.text(xc, 1.0, "0%", ha="center", va="bottom", fontsize=6.0, color="#64748B")
                continue
            if grp_idx == 0 and jp_non[i] >= h - 1.5:
                yl = jp_non[i] + 1.9
            else:
                yl = h + 1.1
            if grp_idx == 2 and us_ild[i] > 0 and eu_ild[i] > 0 and abs(us_ild[i] - eu_ild[i]) < 4.0:
                xc += 0.035
            axB.text(xc, yl, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.0,
                     color=bar_cols[grp_idx], fontweight="bold" if grp_idx == 0 else "normal")

    axB.set_xticks(x_b)
    axB.set_xticklabels(adcs_b, fontsize=6.8)
    axB.set_ylim(0, 62)
    axB.set_ylabel("Reaction-Linked ILD Fatality (%)", fontsize=7.0)
    axB.set_title("B  Reaction-Linked ILD Fatality (HCP Serious)", loc="left", fontsize=7.8, pad=6)
    axB.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.25, labelspacing=0.22)
    axB.grid(False)

    # Panel C: Multivariable Predictors of Fatal ADC-ILD
    axC = fig.add_subplot(gs[1, 0])
    preds = M["east_west_cfr"]["ild_fatal_predictors"]
    p_rows = [
        ("is_tdxd", "T-DXd vs Other"),
        ("is_jp", "Japan vs West"),
        ("age_ge65", "Age ≥ 65 Years"),
        ("hcp", "HCP Reporter"),
        ("polypharm_ge5", "Polypharmacy (≥5)"),
        ("concom_ici", "Concomitant ICI"),
    ]
    yp_c = np.arange(len(p_rows))[::-1]
    axC.axvline(1.0, color="#64748B", lw=0.9, ls="--", zorder=1)
    for i, (pk, plbl) in enumerate(p_rows):
        yb = yp_c[i]
        d_all = preds["all_cause_death"][pk]
        d_np = preds["reaction_linked_death"].get(pk)
        axC.plot([d_all["lo"], d_all["hi"]], [yb + 0.14, yb + 0.14], color="#D55E00", lw=1.3, zorder=3)
        axC.scatter([d_all["or"]], [yb + 0.14], color="#D55E00", marker="o", s=22, zorder=4, edgecolors="white", lw=0.4,
                    label=f"Report-level death (n={preds['n_deaths']})" if i == 0 else None)
        if d_np:
            axC.plot([d_np["lo"], d_np["hi"]], [yb - 0.14, yb - 0.14], color="#0072B2", lw=1.3, zorder=3)
            axC.scatter([d_np["or"]], [yb - 0.14], color="#0072B2", marker="s", s=20, zorder=4, edgecolors="white", lw=0.4,
                        label=f"Reaction-linked ILD death (n={preds['n_reaction_linked_deaths']})" if i == 0 else None)
        if pk in ("is_tdxd", "is_jp"):
            axC.text(d_all["hi"] * 1.07, yb + 0.14, f"{d_all['or']:.2f}", va="center", ha="left", fontsize=6.1, color="#D55E00", fontweight="bold")
            if d_np:
                axC.text(d_np["hi"] * 1.07, yb - 0.14, f"{d_np['or']:.2f}", va="center", ha="left", fontsize=6.1, color="#0072B2", fontweight="bold")

    axC.set_xscale("log")
    axC.set_xlim(0.15, 6.8)
    axC.set_ylim(-1.65, 5.55)
    axC.set_xticks([0.25, 0.5, 1, 2, 4])
    axC.set_xticklabels(["0.25", "0.5", "1", "2", "4"], fontsize=6.5)
    axC.set_yticks(yp_c)
    axC.set_yticklabels([x[1] for x in p_rows], fontsize=6.6)
    axC.set_xlabel("Adjusted OR Among ADC-ILD (n = 1,407)", fontsize=6.9)
    axC.set_title("C  Predictors of Fatal Outcome in ADC-ILD", loc="left", fontsize=7.8, pad=6)
    axC.legend(loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=1, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.22, labelspacing=0.18)
    axC.grid(False)

    # Panel D: External Calibration vs 11 pivotal trials
    axD = fig.add_subplot(gs[1, 1])
    pairs = M["rct_calibration"]["pairs"]
    mk_map = {"ILD": "o", "Cardiotox": "s", "Hepatotox": "^", "Neutropenia_Sepsis": "D", "Stomatitis_Ocular": "P"}
    for pt in pairs:
        # Keep the true coordinates visible for near-coincident points.
        x, y = pt["rct_sae_pct"] + 0.05, pt["faers_pct"]
        col = COL[pt["adc"]]
        overlap = (pt["rct_sae_pct"] == 0 and pt["axis"] == "Cardiotox" and pt["adc"] == "Dato-DXd") or (pt["axis"] == "Stomatitis_Ocular" and pt["adc"] == "T-DXd")
        size = 28 if y >= 4 else 14
        axD.scatter([x], [y], facecolors="none" if overlap else col, marker=mk_map[pt["axis"]],
                    s=32 if overlap else size, edgecolors=col if overlap else "#102A43",
                    linewidths=0.65 if overlap else 0.4, zorder=4)

    ann_targets = [
        ("Dato-DXd", "Stomatitis_Ocular", "Dato Stom./Oc.", (1.95, 32.5)),
        ("SG", "Neutropenia_Sepsis", "SG Neut./Sep.", (3.6, 23.0)),
        ("T-DXd", "ILD", "T-DXd ILD", (5.5, 17.5)),
        ("T-DM1", "Hepatotox", "T-DM1 Hep.", (0.28, 17.2)),
        ("T-DM1", "Cardiotox", "T-DM1 Card.", (0.14, 11.2)),
        ("Dato-DXd", "ILD", "Dato ILD", (3.8, 9.2)),
    ]
    for adc_t, ax_t, lbl, (tx, ty) in ann_targets:
        pt = next(p for p in pairs if p["adc"] == adc_t and p["axis"] == ax_t)
        axD.annotate(lbl, xy=(pt["rct_sae_pct"] + 0.05, pt["faers_pct"]), xytext=(tx, ty), textcoords="data",
                     fontsize=6.0, fontweight="bold", color=COL[adc_t], ha="center", va="center",
                     arrowprops=dict(arrowstyle="-", color=COL[adc_t], lw=0.55, shrinkA=1, shrinkB=2))

    cal = M["rct_calibration"]["drug_block_permutation_summed_sae"]
    axD.text(0.03, 0.96, f"Spearman ρ = {cal['rho']:.3f}\nBlock permutation P = {cal['p']:.3f}",
             transform=axD.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold", color="#102A43",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))

    axD.set_xscale("log")
    axD.set_xlim(0.035, 18.0)
    axD.set_ylim(-1.5, 51.0)
    axD.set_xticks([x + 0.05 for x in (0, 0.2, 0.5, 1, 2, 5, 10)])
    axD.set_xticklabels(["0", "0.2", "0.5", "1", "2", "5", "10"], fontsize=6.5)
    axD.set_xlabel("Pooled SAE share in 11 trials (%, log[x + 0.05])", fontsize=6.9)
    axD.set_ylabel("FAERS Reporting Share (%)", fontsize=7.0)
    axD.set_title("D  External Calibration vs 11 Trials", loc="left", fontsize=7.8, pad=6)
    h_adc = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL[a], ms=4.8, label=a) for a in ("T-DXd", "Dato-DXd", "SG", "T-DM1")]
    drug_key = axD.legend(handles=h_adc, loc="upper right", ncol=2, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               handletextpad=0.2, columnspacing=0.55, borderpad=0.22)
    axD.add_artist(drug_key)
    shape_names = ["ILD", "Cardiac", "Hepatic", "Neut./Sep.", "Stom./Oc."]
    shape_key = [plt.Line2D([], [], marker=m, ls="none", color="#102A43", ms=4, label=n)
                 for m,n in zip(mk_map.values(), shape_names)]
    axD.legend(handles=shape_key, loc="upper center", bbox_to_anchor=(0.50,0.85),
               ncol=5, frameon=False, fontsize=6.0, columnspacing=0.55, handlelength=0.9,
               handletextpad=0.25, borderpad=0)
    axD.grid(False)

    save_fig(fig, "Figure_5", is_main=True)


# ===========================================================================
# FIGURE S1: Direct Head-to-Head 2x2 Contrasts & Weber Launch-Matched 24m
# ===========================================================================
def make_figure_s1():
    fig = plt.figure(figsize=(W_IN, 4.95))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28, left=0.17, right=0.98, top=0.90, bottom=0.14)

    axA = fig.add_subplot(gs[0])
    h2h_axes = ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_only", "Ocular_only", "Diarrhoea_Colitis", "Fatal_NonProg"]
    pairs_cfg = [
        ("T-DXd_vs_T-DM1", "T-DXd vs T-DM1 (DXd/DM1)", COL["T-DXd"], "o", 0.20),
        ("Dato-DXd_vs_SG", "Dato vs SG (DXd/SN-38)", COL["Dato-DXd"], "s", 0.0),
        ("T-DXd_vs_Dato-DXd", "T-DXd vs Dato (HER2/TROP2)", COL["INT"], "D", -0.20),
    ]
    y_h = np.arange(len(h2h_axes))[::-1]
    axA.axvline(1.0, color="#64748B", lw=0.9, ls="--", zorder=1)
    for idx, axk in enumerate(h2h_axes):
        yb = y_h[idx]
        if idx % 2 == 1:
            axA.axhspan(yb - 0.45, yb + 0.45, color="#F8FAFC", zorder=0)
        for pk, plbl, col, mk, dy in pairs_cfg:
            d = M["head_to_head"][pk]["axes"][axk]
            axA.plot([max(0.018, d["aror_lo"]), min(90.0, d["aror_hi"])], [yb + dy, yb + dy], color=col, lw=1.2, zorder=3)
            axA.scatter([max(0.018, min(90.0, d["aror"]))], [yb + dy], color=col, marker=mk, s=20, zorder=4,
                        edgecolors="white", lw=0.35, label=plbl if idx == 0 else None)

    axA.set_xscale("log")
    axA.set_xlim(0.015, 105.0)
    axA.set_ylim(-0.6, 8.65)
    axA.set_xticks([0.02, 0.1, 0.5, 1, 2, 5, 15, 50])
    axA.set_xticklabels(["0.02", "0.1", "0.5", "1", "2", "5", "15", "50"], fontsize=6.4)
    axA.set_yticks(y_h)
    axA.set_yticklabels([AX_LABELS[a] for a in h2h_axes], fontsize=6.7)
    axA.set_xlabel("Direct Pairwise aROR (95% CI, log scale)", fontsize=7.0)
    axA.set_title("A  Direct 2×2 Head-to-Head Contrasts", loc="left", fontsize=7.8, pad=6)
    axA.legend(loc="upper left", ncol=1, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.25, labelspacing=0.22)
    axA.grid(False)

    axB = fig.add_subplot(gs[1])
    wb_axes = ["ILD", "Cardiotox", "Hepatotox", "Neutropenia_Sepsis", "Stomatitis_Ocular", "Fatal_NonProg"]
    adcs = ["T-DXd", "Dato-DXd", "SG", "T-DM1"]
    x_w = np.arange(len(wb_axes))
    bw = 0.19
    for j, adc in enumerate(adcs):
        vals = [M["weber_launch24"]["axes"][axk][adc]["pct"] for axk in wb_axes]
        axB.bar(x_w + (j - 1.5) * bw, vals, width=bw, color=COL[adc], label=f"{adc} (n={M['weber_launch24']['n_by_adc'][adc]})", edgecolor="white", lw=0.4)
    axB.set_xticks(x_w)
    axB.set_xticklabels(["ILD", "Cardio.", "Hepato.", "Neut./\nSepsis", "Stom./\nOcular", "Non-Prog.\nFatal"], fontsize=6.4)
    axB.set_ylabel("Reporting Share in Launch Window (%)", fontsize=7.0)
    axB.set_ylim(0, 38)
    axB.set_title("B  Weber Window (Up to 24 Months)", loc="left", fontsize=7.8, pad=6)
    axB.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axB.grid(False)

    save_fig(fig, "Figure_S1", is_main=False)


# ===========================================================================
# FIGURE S2: Missingness SMD Audit & Primary TTD vs Secondary ITR Sensitivity
# ===========================================================================
def make_figure_s2():
    fig = plt.figure(figsize=(W_IN, 4.75))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.10], wspace=0.44, left=0.16, right=0.98, top=0.90, bottom=0.13)

    axA = fig.add_subplot(gs[0])
    cov_keys = [("age", "Age (years)"), ("female", "Female Sex"), ("hcp", "HCP Reporter"),
                ("japan", "Japan Region"), ("death", "Fatal Outcome"), ("ild", "ILD / Pneumonitis")]
    y_c = np.arange(len(cov_keys))[::-1]
    axA.axvspan(-0.1, 0.1, color="#E2E8F0", alpha=0.7, zorder=0, label="|SMD| < 0.10 Band")
    axA.axvline(0.0, color="#334E68", lw=0.8, ls="--", zorder=1)
    for adc, mk in [("T-DXd", "o"), ("Dato-DXd", "s"), ("SG", "D"), ("T-DM1", "^")]:
        smds = [M["missingness_smd"][adc]["smd_ttd_vs_missing"][k] for k, _ in cov_keys]
        axA.scatter(smds, y_c + {'T-DXd':0.24, 'Dato-DXd':0.08, 'SG':-0.08, 'T-DM1':-0.24}[adc], color=COL[adc], marker=mk, s=28, zorder=4, edgecolors="white", lw=0.4,
                    label=f"{adc} ({M['missingness_smd'][adc]['ttd_available_pct']:.1f}%)")
    axA.set_xlim(-0.32, 1.12)
    axA.set_ylim(-0.6, 6.28)
    axA.set_yticks(y_c)
    axA.set_yticklabels([x[1] for x in cov_keys], fontsize=6.7)
    axA.set_xlabel("Standardized Mean Difference (Present vs Missing)", fontsize=6.8)
    axA.set_title("A  TTD Date Missingness SMD Audit", loc="left", fontsize=7.8, pad=6)
    axA.legend(loc="upper center", bbox_to_anchor=(0.51,1.0), ncol=2, columnspacing=0.75, handlelength=1.1, handletextpad=0.3, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.25, labelspacing=0.22)
    axA.grid(False)

    axB = fig.add_subplot(gs[1])
    pairs_tto = [
        ("SG_Neutropenia_Sepsis", "SG: Neut./Sep.", COL["SG"]),
        ("T-DXd_Neutropenia_Sepsis", "T-DXd: Neut./Sep.", COL["T-DXd"]),
        ("T-DXd_ILD", "T-DXd: ILD/Pneum.", COL["T-DXd"]),
        ("T-DXd_Cardiotox", "T-DXd: Cardiotox.", COL["T-DXd"]),
        ("Dato-DXd_Stomatitis_Ocular", "Dato: Stom./Oc.", COL["Dato-DXd"]),
        ("T-DM1_ILD", "T-DM1: ILD/Pneum.", COL["T-DM1"]),
        ("T-DM1_Hepatotox", "T-DM1: Hepatotox.", COL["T-DM1"]),
        ("T-DM1_Cardiotox", "T-DM1: Cardiotox.", COL["T-DM1"]),
    ]
    y_t = np.arange(len(pairs_tto))[::-1]
    for i, (k, lbl, col) in enumerate(pairs_tto):
        yb = y_t[i]
        p_ttd = M["weibull_tto"]["primary_ttd"][k]
        s_itr = M["weibull_tto"]["secondary_itr"][k]
        axB.plot([p_ttd["median_days"], s_itr["median_days"]], [yb, yb], color="#94A3B8", lw=1.35, zorder=2)
        axB.scatter([p_ttd["median_days"]], [yb], color=col, marker="o", s=30, zorder=4, edgecolors="#102A43", lw=0.4,
                    label="Primary TTD (Exposure Span)" if i == 0 else None)
        axB.scatter([s_itr["median_days"]], [yb], color="white", marker="s", s=28, zorder=4, edgecolors=col, lw=1.25,
                    label="Secondary ITR (Receipt − Start)" if i == 0 else None)
        hi_x = max(p_ttd["median_days"], s_itr["median_days"])
        axB.text(hi_x + 24, yb, f"{p_ttd['median_days']:g} vs {s_itr['median_days']:g} d", va="center", ha="left", fontsize=6.1, color="#000000")

    axB.set_xlim(0, 620)
    axB.set_yticks(y_t)
    axB.set_yticklabels([x[1] for x in pairs_tto], fontsize=6.6)
    axB.set_xlabel("Median Duration (Days)", fontsize=7.0)
    axB.set_title("B  Exposure Span (TTD) vs Receipt Latency (ITR)", loc="left", fontsize=7.6, pad=6)
    axB.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.25)
    axB.grid(False)

    save_fig(fig, "Figure_S2", is_main=False)


if __name__ == "__main__":
    print("Regenerating polished v2 figures (exact 170.0 mm)...", flush=True)
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_s1()
    make_figure_s2()
    print("All 7 polished figures saved!", flush=True)
