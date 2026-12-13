# Unified Conformal Forecasting Benchmark (UCFB v1)

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-conformalbenchmark.org-10b981?style=flat-square)](https://conformalbenchmark.org)
[![Preprint PDF](https://img.shields.io/badge/Preprint-UCFB%20v1%20PDF-3b82f6?style=flat-square)](paper/UCFB_v1_Preprint.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

**UCFB v1** is an open, dual-horizon, seven-pillar, zero-leak benchmark for distribution-free probabilistic time-series forecasting.

- **Live Interactive Portal:** [https://conformalbenchmark.org](https://conformalbenchmark.org) *(also accessible via `conformalbench.org`, `conformalforecasting.org`, `openconformal.org`)*
- **Preprint Paper:** [paper/UCFB_v1_Preprint.pdf](paper/UCFB_v1_Preprint.pdf)
- **Reference Packages:** [`csp-forecaster`](https://github.com/valeman/csp-forecaster) · [`pyconformal`](https://github.com/valeman/pyconformal)

---

## Why UCFB?

Existing forecasting benchmarks typically evaluate only one horizon regime (`H = 1` or `H > 1`), weight collections unequally (allowing one large archive to dominate), split frequency views of the same series across train/test, or silently drop failing methods. **UCFB v1** solves all four:

1. **Dual-Horizon Evaluation:** Joint evaluation on **Track A (`H = 1` online rolling-origin, 336 complete datasets across 13 methods)** and **Track B (`H > 1` multi-step `H = 4..168`, 242 complete datasets / 2,534 matched windows)**.
2. **Seven Equal-Weight Domain Pillars:** Energy/Grid/Weather, Mobility/Traffic, Macro/Economics, Retail/Supply/Health, Cloud/IoT/Web, High-Frequency BOOM, and Multi-Asset Finance — each pillar receives identical `1/7` weight.
3. **Strict Zero-Leak Three-Way Split:** Deterministic canonical-base partitioning (`dev_fast`, `dev_confirm`, and one-shot `sealed_lockbox`) ensuring zero cross-split overlap across sampling frequencies.
4. **Strict Failure Penalties & Formal Inference:** Any crash, timeout, or NaN/Inf receives a `100×` penalty ratio (no silent drops). Every table reports **10,000-draw paired/cluster bootstrap 95% CIs**, **Diebold–Mariano (DM) `t`-statistics with Benjamini–Hochberg FDR control**, and **2,000-draw Hansen–Lunde–Nason 95% Model Confidence Sets (MCS)**.

---

## Headline Results (`UCFB v1`)

### Track A (`H = 1`, `336` Complete Datasets, 7 Equal-Weight Pillars)

![Track A Forest Plot](paper/figures/fig1_track_a_forest.png)

| Rank | Method | rel WIS (7-Pillar) | 95% Bootstrap CI | DM `t` vs Split | BH-FDR `p` | 95% MCS `p` | W/L vs Split | `cov95` | Faults | Med Wall (s) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`CSP_Ultra` (`v1.0.1`)** | **0.6627** | `[0.5847, 0.7509]` | -8.40 | `1.67e-14` | **`1.0000`** | 295/41 | 0.962 | 1* | 4.34 |
| **2** | **`CSP_Plus` (`v1.0.1`)** | **0.6858** | `[0.6201, 0.7524]` | -7.85 | `2.40e-13` | **`0.4125`** | 269/67 | 0.971 | 0 | **0.80** |
| 3 | `CSP` (`v1.0.1`) | 0.7340 | `[0.6585, 0.8100]` | -6.11 | `4.43e-09` | `0.0100` | 180/156 | 0.946 | 0 | **0.32** |
| 4 | `BCACI_clip` | 0.8297 | `[0.7880, 0.8703]` | -6.67 | `2.26e-10` | `0.0100` | 257/79 | 0.946 | 0 | 0.49 |
| 5 | `RCI` | 0.8574 | `[0.8208, 0.8916]` | -7.50 | `1.85e-12` | `0.0020` | 298/38 | 0.934 | 0 | 0.23 |
| 6 | `EnbPI_Ridge` | 0.8618 | `[0.8232, 0.8979]` | -6.22 | `2.80e-09` | `0.0020` | 286/50 | 0.938 | 0 | 0.29 |
| 7 | `AgACI_EnbPI` | 0.8749 | `[0.8271, 0.9257]` | -5.45 | `1.29e-07` | `0.0100` | 285/51 | 0.937 | 0 | 5.21 |
| 8 | `DtACI` | 0.8761 | `[0.8467, 0.9041]` | -8.12 | `5.98e-14` | `0.0005` | 268/68 | 0.924 | 0 | 1.10 |
| 9 | `RollingOriginCP` | 0.8847 | `[0.8550, 0.9135]` | -7.38 | `3.33e-12` | `0.0000` | 235/101 | 0.897 | 0 | 0.85 |
| 10 | `Laplace_skaters` | 0.9161 | `[0.8343, 1.0105]` | -2.56 | `1.17e-02` | `0.0100` | 192/144 | 0.950 | 0 | 9.23 |
| 11 | `WeightedConformal` | 0.9690 | `[0.9561, 0.9806]` | -3.40 | `9.08e-04` | `0.0000` | 149/183 | 0.915 | 0 | 0.07 |
| 12 | `SplitConformal` | 1.0000 | `[1.0000, 1.0000]` | 0.00 | `1.00e+00` | `0.0000` | 0/0 | 0.915 | 0 | 0.08 |
| 13 | `CSP_Legacy` | 1.3631 | `[1.2015, 1.5484]` | +5.54 | `8.92e-08` | `0.0000` | 95/241 | 0.937 | 0 | 0.02 |

\*Resolved in `CSP v1.1.0` (`project_tycho` `rel_wis = 0.3499`, `cov95 = 0.964`, `0` faults), lifting `CSP_Ultra v1.1.0` to `#1` on `sealed_lockbox` (`0.6424`) across all 7/7 pillars.

---

### Track B (`H > 1`, `242` Complete Datasets / `2,534` Matched Windows vs `Laplace 0.17.0`)

![Dual-Horizon Pareto and Calibration](paper/figures/fig3_dual_horizon_pareto.png)

| Method | `all_242` rel CRPS | `all_242` rel MSIS | `all_242` `cov95` | `sealed_lockbox` rel CRPS | `sealed_lockbox` rel MSIS | `sealed_lockbox` `cov95` | Med Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CEP_C4_d92c2fa`** | **0.5965** *(MCS #1)* | **0.5845** | **0.918** | **0.5462** *(MCS #1)* | **0.5490** | **0.935** | **0.096** |
| **`CSP_Ultra v1.1.0` (Direct)** | **0.6875** | **0.6721** | **0.896** | **0.6386** | **0.5877** | **0.929** | 0.290 |
| **`CSP_Plus v1.1.0` (Direct)** | **0.6909** | **0.6757** | **0.896** | **0.6425** | **0.5920** | **0.928** | 0.260 |
| `CSP_Ultra v1.0.1` (Rec.) | 0.7091 | 1.1250 | 0.622 | 0.6593 | 0.9857 | 0.667 | 0.204 |
| `CSP_Plus v1.0.1` (Rec.) | 0.7216 | 1.0322 | 0.678 | 0.6755 | 0.9107 | 0.715 | 0.126 |
| `CSP` (native direct) | 0.7333 | 0.7390 | 0.876 | 0.6649 | 0.6730 | 0.907 | **0.030** |
| `Laplace_0.17.0` | 1.0000 | 1.0000 | 0.956 | 1.0000 | 1.0000 | 0.958 | 2.591 |

---

## Repository Layout

```text
ucfb/
├── ucfb/
│   ├── score_ucfb.py           # Equal-weight 7-pillar & matched-window aggregator
│   └── stats_and_tables.py     # 10,000-draw bootstrap CIs, BH-FDR DM & 2,000-draw MCS
├── results/
│   ├── ucfb_v1_formal_stats.json
│   ├── ucfb_v1_formal_tables.md
│   ├── report_all.txt
│   ├── report_sealed_lockbox.txt
│   └── v110_lockbox_summary.json
└── paper/
    ├── UCFB_v1_Preprint.pdf
    ├── UCFB_v1_Preprint.tex
    ├── make_figures.py
    └── figures/                # 4 publication-grade 300-DPI vector figures
```

## Quick Start & Figure Reproduction

```bash
pip install -e .
python paper/make_figures.py
```

## Citation

```bibtex
@article{manokhin2026ucfb,
  title   = {The Unified Conformal Forecasting Benchmark (UCFB v1):
             A Dual-Horizon, Seven-Pillar, Zero-Leak Evaluation of
             Distribution-Free Probabilistic Time-Series Forecasters},
  author  = {Manokhin, Valery},
  year    = {2026},
  url     = {https://conformalbenchmark.org},
  note    = {UCFB v1 Frozen Release (Track A: 336 datasets; Track B: 242 datasets / 2,534 windows)}
}
```
