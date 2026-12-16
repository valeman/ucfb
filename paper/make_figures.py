#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for UCFB v1.3 Preprint PDF."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PAPER_DIR.parent / "results"
FIG_DIR = PAPER_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

PILLAR_ORDER = [
    "P1_Energy_Grid_Weather",
    "P2_Mobility_Traffic",
    "P3_Macro_Economics_Classic",
    "P4_Retail_Supply_Health",
    "P5_Cloud_IoT_Web",
    "P6_HighFreq_BOOM",
    "P7_MultiAsset_Finance",
]
PILLAR_SHORT = ["P1\nEnergy", "P2\nMobility", "P3\nMacro", "P4\nRetail/Hlth", "P5\nCloud/IoT", "P6\nBOOM", "P7\nFinance"]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stats_path = RESULTS_DIR / "ucfb_v1_3_cepc9_stats.json"
    if not stats_path.exists():
        stats_path = RESULTS_DIR / "ucfb_v1_2_cepc6_stats.json"
    if not stats_path.exists():
        stats_path = RESULTS_DIR / "ucfb_v1_1_cfv031_stats.json"
    if not stats_path.exists():
        stats_path = RESULTS_DIR / "ucfb_v1_formal_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    # Build pillars_by_method[method][pillar] from pillars_all
    pillars_by_method: dict[str, dict[str, float]] = {}
    for p, arr in stats["pillars_all"].items():
        for rec in arr:
            pillars_by_method.setdefault(rec["method"], {})[p] = float(rec["rel_wis"])

    # --- Figure 1: Track A Forest Plot with 95% Bootstrap CIs & MCS ---
    ta_all = stats["track_a"]["all"]["table"]
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    y_pos = np.arange(len(ta_all))[::-1]
    for idx, r in enumerate(ta_all):
        yp = y_pos[idx]
        m = r["method"]
        val, lo, hi = r["rel_wis_7p"], r["ci95_lo"], r["ci95_hi"]
        in_mcs = r["mcs_p"] >= 0.05
        is_cf = m.startswith("ConformalAuto")
        if in_mcs and is_cf:
            col = "#0284c7"  # sky-blue for ConformalAuto* MCS leaders
        elif in_mcs:
            col = "#0f766e"  # emerald for CSP MCS leaders
        elif is_cf:
            col = "#0369a1"
        elif m.startswith("CSP"):
            col = "#2563eb"
        elif val > 1.0:
            col = "#b91c1c"
        else:
            col = "#475569"
        ax.errorbar(
            val, yp,
            xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.5, capsize=2.8, markersize=6.0, zorder=3,
        )
        lbl_txt = f"{val:.3f}" + ("  [95% MCS]" if in_mcs else "")
        ax.text(hi + 0.022, yp, lbl_txt, va="center", fontsize=7.8, color=col, fontweight="bold" if in_mcs else "normal")
    ax.axvline(1.0, color="#64748b", linestyle="--", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["method"] for r in ta_all], fontsize=8.3)
    ax.set_xlabel("Equal-Weight 7-Pillar Geometric Mean Relative WIS (Lower Is Better)")
    n_ta = len(ta_all)
    ax.set_title(f"Track A (H = 1, n = 336 Units, {n_ta} Methods): Relative WIS with 95% Stratified Bootstrap CIs")
    ax.set_xlim(0.50, 1.16)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(FIG_DIR / "fig1_track_a_forest.pdf")
    fig.savefig(FIG_DIR / "fig1_track_a_forest.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: 7-Pillar Heatmap ---
    methods_ord = [r["method"] for r in ta_all]
    mat = np.array([[pillars_by_method[m][p] for p in PILLAR_ORDER] for m in methods_ord], dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    im = ax.imshow(np.clip(mat, 0.35, 1.35), cmap="RdYlGn_r", aspect="auto", vmin=0.42, vmax=1.18)
    ax.set_xticks(np.arange(len(PILLAR_ORDER)))
    ax.set_xticklabels(PILLAR_SHORT, fontsize=8.2)
    ax.set_yticks(np.arange(len(methods_ord)))
    ax.set_yticklabels(methods_ord, fontsize=8.0)
    for i in range(len(methods_ord)):
        for j in range(len(PILLAR_ORDER)):
            v = mat[i, j]
            is_best = np.isclose(v, np.min(mat[:, j]), atol=1e-4)
            ax.text(
                j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.4,
                fontweight="bold" if is_best else "normal",
                color="white" if (v < 0.54 or v > 1.06) else "#0f172a",
            )
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Relative WIS vs SplitConformal", fontsize=8.5)
    ax.set_title("Track A (H = 1, n = 336): Relative WIS Across Seven Equal-Weight Domain Pillars")
    fig.savefig(FIG_DIR / "fig2_pillar_heatmap.pdf")
    fig.savefig(FIG_DIR / "fig2_pillar_heatmap.png", dpi=220)
    plt.close(fig)

    # --- Figure 3: Dual-Horizon Pareto & Calibration Diagnostic ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # Panel (a): Track A Speed vs Accuracy Pareto Frontier
    a_labels = {
        "ConformalAutoForecast": (0.86, -0.014, "right"),
        "ConformalAutoARIMA":    (1.16, -0.008, "left"),
        "ConformalAutoETS":      (0.84,  0.006, "right"),
        "ConformalAutoMFLES":    (1.18, -0.002, "left"),
        "ConformalAutoTBATS":    (0.84,  0.016, "right"),
        "CEP_C9_bc789e4":        (0.84, -0.008, "right"),
        "CEP_C6_dfece1f":        (0.84,  0.008, "right"),
        "CSP_Ultra":             (0.86, -0.012, "right"),
        "CSP_Plus":              (1.25,  0.014, "left"),
        "CSP":                   (1.15,  0.006, "left"),
        "BCACI_clip":            (1.15, -0.004, "left"),
        "RCI":                   (0.84,  0.004, "right"),
        "Laplace_skaters":       (0.84, -0.006, "right"),
        "SplitConformal":        (1.14,  0.006, "left"),
    }
    for r in ta_all:
        m = r["method"]
        x = max(r["med_wall_s"], 0.04)
        y = r["rel_wis_7p"]
        in_mcs = r["mcs_p"] >= 0.05
        is_cf = m.startswith("ConformalAuto")
        col = "#0284c7" if is_cf else ("#0f766e" if in_mcs else ("#2563eb" if m.startswith("CSP") else ("#e11d48" if "Laplace" in m else "#64748b")))
        ax1.scatter(x, y, s=62 if in_mcs else 36, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        if m in a_labels:
            xm, dy, ha = a_labels[m]
            short = m.replace("Conformal", "") if is_cf else m
            ax1.text(x * xm, y + dy, short, fontsize=7.4, ha=ha, va="center",
                     fontweight="bold" if in_mcs else "normal", color="#0f172a")
    ax1.set_xscale("log")
    ax1.set_xlim(0.045, 320.0)
    ax1.set_ylim(0.56, 1.05)
    ax1.set_xlabel("Median Wall Time per Unit (s, log scale)")
    ax1.set_ylabel("7-Pillar rel WIS (H = 1)")
    ax1.set_title("(a) Track A Speed vs Accuracy Pareto Frontier")
    ax1.grid(True, alpha=0.25)

    # Panel (b): Track B Accuracy vs Calibration
    tb_all = list(stats["track_b"]["all"]["table"])
    ax2.axvline(0.95, color="#059669", linestyle="--", linewidth=1.2)
    ax2.axvspan(0.90, 0.96, color="#10b981", alpha=0.09)
    b_labels = {
        "CEP_C9_bc789e4":        ( 0.012, -0.018, "left"),
        "CEP_C6_dfece1f":        (-0.012, -0.018, "right"),
        "CEP_C4_d92c2fa":        (-0.012,  0.008, "right"),
        "ConformalAutoETS":      ( 0.010,  0.004, "left"),
        "ConformalAutoARIMA":    (-0.012, -0.010, "right"),
        "ConformalAutoForecast": ( 0.012,  0.014, "left"),
        "ConformalAutoTBATS":    (-0.015, -0.006, "right"),
        "CSP_Ultra_v110":        ( 0.014,  0.020, "left"),
        "CSP_Plus_v110":         ( 0.014,  0.044, "left"),
        "ConformalAutoTheta":    (-0.016,  0.000, "right"),
        "CSP_Ultra":             ( 0.010, -0.014, "left"),
        "CSP_Plus":              ( 0.010,  0.014, "left"),
        "CSP":                   (-0.016,  0.016, "right"),
        "ConformalAutoMFLES":    (-0.016,  0.036, "right"),
        "Laplace_0.17.0":        (-0.012,  0.000, "right"),
    }
    for r in tb_all:
        cx, cy = r["cov95"], r["rel_crps"]
        m = r["method"]
        is_cf = m.startswith("ConformalAuto")
        col = "#0f766e" if "CEP" in m else ("#0284c7" if is_cf else ("#d97706" if "v110" in m else ("#dc2626" if cx < 0.75 else ("#e11d48" if "Laplace" in m else "#2563eb"))))
        ax2.scatter(cx, cy, s=60 if ("CEP" in m or is_cf or "v110" in m) else 44, color=col, edgecolor="white", linewidth=0.75, zorder=4)
        if m in b_labels:
            dx, dy, ha = b_labels[m]
            short = m.replace("Conformal", "") if is_cf else m
            ax2.text(cx + dx, cy + dy, short, fontsize=7.3, ha=ha, va="center",
                     fontweight="bold" if ("CEP" in m or m in ("ConformalAutoETS", "ConformalAutoARIMA", "ConformalAutoForecast", "CSP_Ultra_v110")) else "normal",
                     color="#0f172a")
    u101 = next((r for r in tb_all if r["method"] == "CSP_Ultra"), None)
    u110 = next((r for r in tb_all if r["method"] == "CSP_Ultra_v110"), None)
    if u101 and u110:
        ax2.annotate("", xy=(u110["cov95"] - 0.01, u110["rel_crps"]), xytext=(u101["cov95"] + 0.01, u101["rel_crps"]),
                     arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.5, ls="--"))
    ax2.set_xlim(0.56, 1.03)
    ax2.set_ylim(0.54, 1.05)
    ax2.set_xlabel("Empirical 95% Coverage (Target = 0.95)")
    ax2.set_ylabel("rel CRPS vs Laplace 0.17.0 (H > 1)")
    n_tb = len(tb_all)
    ax2.set_title(f"(b) Track B (242 views, {n_tb} Methods): Accuracy vs Calibration")
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dual_horizon_pareto.pdf")
    fig.savefig(FIG_DIR / "fig3_dual_horizon_pareto.png", dpi=220)
    plt.close(fig)

    # --- Figure 4: Zero-Leak Split Generalization (Dev-Confirm vs Sealed Lockbox) ---
    dc = {r["method"]: r["rel_wis_7p"] for r in stats["track_a"]["dev_confirm"]["table"]}
    sl = {r["method"]: r["rel_wis_7p"] for r in stats["track_a"]["sealed_lockbox"]["table"]}
    common = [m for m in methods_ord if m in dc and m in sl]
    xs = np.array([dc[m] for m in common])
    ys = np.array([sl[m] for m in common])
    corr = float(np.corrcoef(xs, ys)[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.plot([0.56, 1.04], [0.56, 1.04], "--", color="#94a3b8", lw=1.1)
    lbl4 = {
        "ConformalAutoForecast": ( 0.012, -0.022, "left"),
        "ConformalAutoETS":      (-0.012, -0.008, "right"),
        "CEP_C9_bc789e4":        (-0.012,  0.014, "right"),
        "CEP_C6_dfece1f":        ( 0.014,  0.012, "left"),
        "CSP_Ultra":             ( 0.000,  0.024, "center"),
        "CSP_Plus":              ( 0.014, -0.008, "left"),
        "CSP":                   ( 0.012,  0.006, "left"),
        "BCACI_clip":            ( 0.012, -0.006, "left"),
        "Laplace_skaters":       ( 0.012,  0.004, "left"),
        "SplitConformal":        (-0.014,  0.014, "right"),
    }
    for m, xv, yv in zip(common, xs, ys):
        is_cf = m.startswith("ConformalAuto")
        col = "#0284c7" if is_cf else ("#0f766e" if m in ("CSP_Ultra", "CSP_Plus", "CEP_C6_dfece1f", "CEP_C9_bc789e4") else ("#2563eb" if m == "CSP" else "#475569"))
        ax.scatter(xv, yv, s=48, color=col, edgecolor="white", lw=0.7, zorder=4)
        if m in lbl4:
            dx, dy, ha = lbl4[m]
            short = m.replace("Conformal", "") if is_cf else m
            ax.text(xv + dx, yv + dy, short, fontsize=7.5, ha=ha, va="center")
    ax.set_xlim(0.55, 1.06)
    ax.set_ylim(0.55, 1.06)
    ax.set_xlabel("Dev-Confirm 7-Pillar rel WIS (n = 127)")
    ax.set_ylabel("Sealed-Lockbox 7-Pillar rel WIS (n = 128)")
    ax.set_title(f"Cross-Split Generalization Across SHA-256 Canonical-Base Splits ({len(common)} Methods, r = {corr:.3f})")
    ax.grid(True, alpha=0.25)
    fig.savefig(FIG_DIR / "fig4_lockbox_vs_dev.pdf")
    fig.savefig(FIG_DIR / "fig4_lockbox_vs_dev.png", dpi=220)
    plt.close(fig)
    print(f"GENERATED 4 UCFB v1.3 FIGURES SUCCESSFULLY ({n_ta} Track A, {n_tb} Track B, r={corr:.3f})")


if __name__ == "__main__":
    main()
