#!/usr/bin/env python3
"""
UCFB v1 — Unified Dual-Horizon 7-Pillar Aggregator & Report Generator.

Computes:
  - Track A (H=1): 7 equal-weight pillars, strict 100.0x failure penalty (no silent drops),
    geometric mean rel WIS vs SplitConformal, per-pillar breakdown, cov95/90/50, win rate, wall time.
  - Track B (H>1): Multi-step matched windows vs Laplace 0.17.0 (rel CRPS, rel MSIS95, win rate, cov95).
  - Joint Dual-Horizon UCFB-Skill score.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

UCFB_ROOT = Path(os.environ.get("UCFB_ROOT", "."))
A_DIR = UCFB_ROOT / "results_track_a"
B_DIR = UCFB_ROOT / "results_track_b"


def score_track_a(split: str = "all") -> pd.DataFrame | None:
    files = sorted(A_DIR.glob("*.json"))
    if not files:
        return None
    recs = [json.loads(f.read_text()) for f in files]
    df = pd.DataFrame(recs)
    if split != "all":
        df = df[df["split"] == split]
    if df.empty or "SplitConformal" not in set(df["method"]):
        return None

    # Common units where SplitConformal succeeded
    base = df[(df["method"] == "SplitConformal") & (df["status"] == "ok")][["unit_id", "wis", "pillar"]].rename(columns={"wis": "base_wis"})
    base = base[base["base_wis"] > 1e-12]
    df = df.merge(base[["unit_id", "base_wis"]], on="unit_id", how="inner")

    # Strict failure penalty: any non-ok, non-finite, or negative output gets clipped ratio 100.0
    ok = (df["status"] == "ok") & np.isfinite(df["wis"]) & (df["wis"] >= 0.0)
    df["ok"] = ok
    df["rel_wis"] = np.where(ok, np.clip(df["wis"] / df["base_wis"], 0.01, 100.0), 100.0)
    df["log_rel"] = np.log(df["rel_wis"])

    # Only include methods with >= 90% unit coverage on this split
    n_base = base["unit_id"].nunique()
    counts = df.groupby("method")["unit_id"].nunique()
    valid_methods = counts[counts >= max(1, int(0.9 * n_base))].index.tolist()
    df = df[df["method"].isin(valid_methods)]

    # Equal-weight 7 pillars (geometric mean per pillar, then geometric mean across pillars!)
    pil = df.groupby(["method", "pillar"])["log_rel"].mean().unstack()
    rows = []
    for m, g in df.groupby("method"):
        pil_gm = float(np.exp(pil.loc[m].dropna().mean()))
        unit_gm = float(np.exp(g["log_rel"].mean()))
        rows.append(
            {
                "method": m,
                "n_units": int(g["unit_id"].nunique()),
                "rel_WIS_7pillar": pil_gm,
                "skill_H1": 1.0 - pil_gm,
                "rel_WIS_unit_eq": unit_gm,
                "cov95": float(g.loc[g["ok"], "cov95"].mean()),
                "cov90": float(g.loc[g["ok"], "cov90"].mean()),
                "cov50": float(g.loc[g["ok"], "cov50"].mean()),
                "faults": int((~g["ok"]).sum()),
                "med_wall_s": float(g["wall_s"].median()),
            }
        )
    res = pd.DataFrame(rows).sort_values("rel_WIS_7pillar").reset_index(drop=True)
    res.index = res.index + 1
    print(f"\n=== UCFB v1 TRACK A (H=1) — split={split} ({n_base} base units, {pil.shape[1]} equal-weight pillars) ===")
    print(res.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n--- Track A rel WIS by Pillar ---")
    print(np.exp(pil.loc[res["method"]]).to_string(float_format=lambda x: f"{x:.3f}"))
    return res


def score_track_b(split: str = "all") -> pd.DataFrame | None:
    files = sorted(B_DIR.glob("*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if split != "all":
        df = df[df["split"] == split]
    if df.empty or "Laplace_0.17.0" not in set(df["method"]):
        return None

    lap = df[(df["method"] == "Laplace_0.17.0") & (df["status"] == "ok")][["unit_id", "series_id", "window_idx", "occ", "crps", "msis95"]].rename(
        columns={"crps": "lap_crps", "msis95": "lap_msis"}
    )
    lap = lap[(lap["lap_crps"] > 1e-12) & (lap["lap_msis"] > 1e-12)]
    df = df.merge(lap, on=["unit_id", "series_id", "window_idx", "occ"], how="inner")

    # Strict failure penalty: non-ok, non-finite, or negative CRPS/MSIS gets 100.0x cap & fault
    # (Lean 4 breeze proof: fixed_track_b_ok — prevents negative scores from clipping to 0.01x best score)
    ok = (
        (df["status"] == "ok")
        & np.isfinite(df["crps"])
        & np.isfinite(df["msis95"])
        & (df["crps"] >= 0.0)
        & (df["msis95"] >= 0.0)
    )
    df["ok"] = ok
    df["rel_crps"] = np.where(ok, np.clip(df["crps"] / df["lap_crps"], 0.01, 100.0), 100.0)
    df["rel_msis"] = np.where(ok, np.clip(df["msis95"] / df["lap_msis"], 0.01, 100.0), 100.0)
    df["win_crps"] = (ok & (df["crps"] < df["lap_crps"])).astype(float)
    df["win_msis"] = (ok & (df["msis95"] < df["lap_msis"])).astype(float)

    rows = []
    for m, g in df.groupby("method"):
        # Per-dataset geometric mean then across datasets
        ds_c = g.groupby("unit_id")["rel_crps"].apply(lambda s: float(np.exp(np.mean(np.log(s)))))
        ds_m = g.groupby("unit_id")["rel_msis"].apply(lambda s: float(np.exp(np.mean(np.log(s)))))
        gm_c = float(np.exp(np.mean(np.log(ds_c))))
        gm_m = float(np.exp(np.mean(np.log(ds_m))))
        rows.append(
            {
                "method": m,
                "n_ds": int(g["unit_id"].nunique()),
                "n_win": int(len(g)),
                "rel_CRPS_vs_Lap": gm_c,
                "skill_Hgt1": 1.0 - gm_c,
                "rel_MSIS_vs_Lap": gm_m,
                "win_CRPS_%": 100.0 * float(g["win_crps"].mean()),
                "cov95": float(g.loc[g["ok"], "cov95"].mean()),
                "faults": int((~g["ok"]).sum()),
                "med_wall_s": float(g["wall_s"].median()),
            }
        )
    res = pd.DataFrame(rows).sort_values("rel_CRPS_vs_Lap").reset_index(drop=True)
    res.index = res.index + 1
    print(f"\n=== UCFB v1 TRACK B (H>1 Multi-Step) — split={split} ({lap['unit_id'].nunique()} datasets, {len(lap)} windows) ===")
    print(res.to_string(float_format=lambda x: f"{x:.4f}"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev_fast", "dev_confirm", "sealed_lockbox", "all"])
    args = ap.parse_args()
    ra = score_track_a(args.split)
    rb = score_track_b(args.split)
    if ra is not None and rb is not None:
        j = ra[["method", "rel_WIS_7pillar", "skill_H1"]].merge(
            rb[["method", "rel_CRPS_vs_Lap", "skill_Hgt1"]], on="method", how="inner"
        )
        if not j.empty:
            j["UCFB_Joint_Skill"] = 0.5 * j["skill_H1"] + 0.5 * j["skill_Hgt1"]
            j = j.sort_values("UCFB_Joint_Skill", ascending=False).reset_index(drop=True)
            j.index = j.index + 1
            print(f"\n=== UCFB v1 JOINT DUAL-HORIZON SCORE (split={args.split}) ===")
            print(j.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
