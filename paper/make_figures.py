#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for UCFB v1 Preprint PDF and web JSON bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PAPER_DIR.parent / "results"
WEB_DATA_DIR = PAPER_DIR.parent / "results"
FIG_DIR = PAPER_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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


def parse_pillar_table(report_path: Path) -> dict[str, dict[str, float]]:
    text = report_path.read_text(encoding="utf-8")
    m = re.search(r"--- Track A rel WIS by Pillar ---\n(.*?)\n\n=== UCFB v1 TRACK B", text, re.S)
    if not m:
        raise RuntimeError(f"Could not locate pillar table in {report_path}")
    lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
    headers = lines[0].split()[1:]  # skip 'pillar'
    # line 1 is 'method'
    out: dict[str, dict[str, float]] = {}
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) < 1 + len(headers):
            continue
        meth = parts[0]
        vals = [float(x) for x in parts[1 : 1 + len(headers)]]
        out[meth] = dict(zip(headers, vals))
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    stats = json.loads((RESULTS_DIR / "ucfb_v1_formal_stats.json").read_text(encoding="utf-8"))
    pillars_by_method = parse_pillar_table(RESULTS_DIR / "report_all.txt")

    # Optional v1.1.0 one-shot lockbox summary if synced
    v110_path = RESULTS_DIR / "v110_lockbox_summary.json"
    v110 = json.loads(v110_path.read_text(encoding="utf-8")) if v110_path.exists() else None

    # --- Figure 1: Track A Forest Plot with 95% Bootstrap CIs & MCS ---
    ta_all = stats["track_a"]["all"]["table"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y_pos = np.arange(len(ta_all))[::-1]
    for idx, r in enumerate(ta_all):
        yp = y_pos[idx]
        val, lo, hi = r["rel_wis_7p"], r["ci95_lo"], r["ci95_hi"]
        in_mcs = r["mcs_p"] >= 0.05
        col = "#0f766e" if in_mcs else ("#2563eb" if r["method"].startswith("CSP") and r["method"] != "CSP_Legacy" else ("#b91c1c" if val > 1.0 else "#475569"))
        ax.errorbar(val, yp, xerr=[[max(0, val - lo)], [max(0, hi - val)]], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3, markersize=6.5, zorder=3)
        lbl_txt = f"{val:.3f}" + ("  [95% MCS]" if in_mcs else "")
        ax.text(hi + 0.025, yp, lbl_txt, va="center", fontsize=8.0, color=col, fontweight="bold" if in_mcs else "normal")
    ax.axvline(1.0, color="#64748b", linestyle="--", linewidth=1.1, label="SplitConformal (1.000)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["method"] for r in ta_all], fontsize=8.5)
    ax.set_xlabel("Equal-Weight 7-Pillar Geometric Mean Relative WIS (Lower Is Better)")
    ax.set_title("Track A (H = 1, n = 336 Units): Relative WIS with 95% Stratified Bootstrap CIs")
    ax.set_xlim(0.50, 1.72)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(FIG_DIR / "fig1_track_a_forest.pdf")
    fig.savefig(FIG_DIR / "fig1_track_a_forest.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: 7-Pillar Heatmap ---
    methods_ord = [r["method"] for r in ta_all]
    mat = np.array([[pillars_by_method[m][p] for p in PILLAR_ORDER] for m in methods_ord], dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    im = ax.imshow(np.clip(mat, 0.35, 1.35), cmap="RdYlGn_r", aspect="auto", vmin=0.40, vmax=1.20)
    ax.set_xticks(np.arange(len(PILLAR_ORDER)))
    ax.set_xticklabels(PILLAR_SHORT, fontsize=8.2)
    ax.set_yticks(np.arange(len(methods_ord)))
    ax.set_yticklabels(methods_ord, fontsize=8.2)
    for i in range(len(methods_ord)):
        for j in range(len(PILLAR_ORDER)):
            v = mat[i, j]
            is_best = np.isclose(v, np.min(mat[:, j]), atol=1e-4)
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if is_best else "normal",
                    color="white" if (v < 0.56 or v > 1.08) else "#0f172a")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Relative WIS vs SplitConformal", fontsize=8.5)
    ax.set_title("Track A (H = 1, n = 336): Relative WIS Across Seven Equal-Weight Domain Pillars")
    fig.savefig(FIG_DIR / "fig2_pillar_heatmap.pdf")
    fig.savefig(FIG_DIR / "fig2_pillar_heatmap.png", dpi=220)
    plt.close(fig)

    # --- Figure 3: Dual-Horizon Pareto & Calibration Diagnostic ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for r in ta_all:
        if r["method"] == "CSP_Legacy":
            continue
        x = max(r["med_wall_s"], 0.02)
        y = r["rel_wis_7p"]
        in_mcs = r["mcs_p"] >= 0.05
        col = "#0f766e" if in_mcs else ("#2563eb" if r["method"].startswith("CSP") else "#64748b")
        ax1.scatter(x, y, s=60 if in_mcs else 36, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        if r["method"] in ("CSP_Ultra", "CSP_Plus", "CSP", "BCACI_clip", "RCI", "Laplace_skaters", "SplitConformal"):
            dx, ha = (0.82, "right") if r["method"] == "Laplace_skaters" else (1.14, "left")
            ax1.text(x * dx, y + (0.006 if r["method"] != "CSP_Plus" else -0.014), r["method"], fontsize=7.6, ha=ha, fontweight="bold" if in_mcs else "normal", color="#0f172a")
    ax1.set_xscale("log")
    ax1.set_xlabel("Median Wall Time per Unit (s, log scale)")
    ax1.set_ylabel("7-Pillar rel WIS (H = 1)")
    ax1.set_title("(a) Track A Speed vs Accuracy Pareto Frontier")
    ax1.grid(True, alpha=0.25)

    tb_all = list(stats["track_b"]["all"]["table"])
    if v110 and "all_242" in v110:
        for extra in v110["all_242"]:
            if extra["method"] in ("CSP_Plus_v110", "CSP_Ultra_v110"):
                tb_all.append(extra)
    ax2.axvline(0.95, color="#059669", linestyle="--", linewidth=1.2, label="Nominal 95% cov")
    for r in tb_all:
        cx, cy = r["cov95"], r["rel_crps"]
        m = r["method"]
        col = "#0f766e" if "CEP" in m else ("#d97706" if "v110" in m else ("#dc2626" if cx < 0.75 else "#2563eb"))
        ax2.scatter(cx, cy, s=64, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        off_x = -0.012 if cx > 0.90 else 0.010
        ha = "right" if cx > 0.90 else "left"
        off_y = 0.015 if m == "CSP_Plus_v110" else (-0.018 if m == "CSP_Ultra_v110" else 0.005)
        ax2.text(cx + off_x, cy + off_y, m, fontsize=7.5, ha=ha, fontweight="bold" if ("CEP" in m or "v110" in m) else "normal", color="#0f172a")
    # Draw arrow from CSP_Ultra v1.0.1 -> v1.1.0 if present
    u101 = next((r for r in tb_all if r["method"] == "CSP_Ultra"), None)
    u110 = next((r for r in tb_all if r["method"] == "CSP_Ultra_v110"), None)
    if u101 and u110:
        ax2.annotate("", xy=(u110["cov95"] - 0.01, u110["rel_crps"]), xytext=(u101["cov95"] + 0.01, u101["rel_crps"]),
                     arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.6, ls="--"))
    ax2.set_xlim(0.56, 0.99)
    ax2.set_ylim(0.52, 1.05)
    ax2.set_xlabel("Empirical 95% Coverage (Target = 0.95)")
    ax2.set_ylabel("rel CRPS vs Laplace 0.17.0 (H > 1)")
    ax2.set_title("(b) Track B (242 ds): Accuracy vs Calibration")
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
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot([0.55, 1.60], [0.55, 1.60], "--", color="#94a3b8", lw=1.1, label="y = x")
    for m, xv, yv in zip(common, xs, ys):
        col = "#0f766e" if m in ("CSP_Ultra", "CSP_Plus") else ("#2563eb" if m == "CSP" else "#475569")
        ax.scatter(xv, yv, s=48, color=col, edgecolor="white", lw=0.7, zorder=4)
        if m in ("CSP_Ultra", "CSP_Plus", "CSP", "BCACI_clip", "Laplace_skaters", "SplitConformal", "CSP_Legacy"):
            ax.text(xv + 0.018, yv - 0.008, m, fontsize=7.6)
    ax.set_xlabel("Dev-Confirm 7-Pillar rel WIS (n = 127)")
    ax.set_ylabel("Sealed-Lockbox 7-Pillar rel WIS (n = 128)")
    ax.set_title(f"Zero-Leak Generalization Across SHA-256 Splits (r = {corr:.3f})")
    ax.grid(True, alpha=0.25)
    fig.savefig(FIG_DIR / "fig4_lockbox_vs_dev.pdf")
    fig.savefig(FIG_DIR / "fig4_lockbox_vs_dev.png", dpi=220)
    plt.close(fig)

    # --- Build Web Portal JSON Data Bundle ---
    pillars_web = {}
    for p in PILLAR_ORDER:
        arr = [{"method": m, "rel_wis": round(pillars_by_method[m][p], 4)} for m in methods_ord]
        arr.sort(key=lambda d: d["rel_wis"])
        pillars_web[p] = arr

    web_data = {
        "version": "UCFB_v1",
        "manifest_sha256": stats["manifest_sha256"],
        "track_a": stats["track_a"],
        "track_b": stats["track_b"],
        "pillars_all": pillars_web,
    }
    # Merge one-shot v1.1.0 Track B confirmation rows into web Track B tables cleanly
    if v110:
        for sp_key, v_key in [("sealed_lockbox", "sealed_lockbox"), ("all", "all_242")]:
            if v_key in v110:
                existing_m = {r["method"] for r in web_data["track_b"][sp_key]["table"]}
                for extra in v110[v_key]:
                    if extra["method"] not in existing_m:
                        web_data["track_b"][sp_key]["table"].append(extra)
                web_data["track_b"][sp_key]["table"].sort(key=lambda r: r["rel_crps"])

    (WEB_DATA_DIR / "ucfb_v1_data.json").write_text(json.dumps(web_data, indent=2), encoding="utf-8")
    print("GENERATED 4 FIGURES + web/data/ucfb_v1_data.json SUCCESSFULLY")


if __name__ == "__main__":
    main()
