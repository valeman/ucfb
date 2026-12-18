# Unified Conformal Forecasting Benchmark (UCFB v1.2)

> **Official Conformal Prediction Hub:** **[ConformalPrediction.com](https://conformalprediction.com/)** — Books, Blazing-Fast `pyconformal` & `conformalforecasting`, Guides, 24-Question FAQ & Audited Literature Directory (`/awesome/`).

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-conformalbenchmark.org-10b981?style=flat-square)](https://conformalbenchmark.org)
[![Preprint PDF](https://img.shields.io/badge/Preprint-UCFB%20v1.2%20PDF-3b82f6?style=flat-square)](paper/UCFB_v1_Preprint.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

**UCFB** is an open, dual-horizon, seven-pillar, zero-leak benchmark for distribution-free probabilistic time-series forecasting. Release **UCFB v1.2** preserves the frozen v1 SHA-256 splits unchanged while expanding Track A to **19 methods** and Track B to **14 methods** (adding the full dual-horizon `CEP_C6_dfece1f` research champion alongside all six unified statistical conformal forecasters from `conformalforecasting` and direct multi-step `CSP v1.1.0`).

- **Live Interactive Portal:** [https://conformalbenchmark.org](https://conformalbenchmark.org) *(also accessible via `conformalbench.org`, `conformalforecasting.org`, `openconformal.org`)*
- **Preprint Paper:** [paper/UCFB_v1_Preprint.pdf](paper/UCFB_v1_Preprint.pdf)
- **Reference Packages:** [`conformalforecasting`](https://github.com/valeman/conformalforecasting) · [`csp-forecaster`](https://github.com/valeman/csp-forecaster) · [`pyconformal`](https://github.com/valeman/pyconformal)

---

## Why UCFB?

Existing forecasting benchmarks typically evaluate only one horizon regime (H = 1 or H > 1), weight collections unequally (allowing one large archive to dominate), split frequency views of the same series across train/test, or silently drop failing methods. **UCFB** solves all four:

1. **Dual-Horizon Evaluation:** Joint evaluation on **Track A (H = 1 online rolling-origin, 336 complete datasets across 19 methods)** and **Track B (H > 1 multi-step H = 4..168, 242 complete datasets / 2,534 matched windows across 14 methods)**.
2. **Seven Equal-Weight Domain Pillars:** Energy/Grid/Weather, Mobility/Traffic, Macro/Economics, Retail/Supply/Health, Cloud/IoT/Web, High-Frequency BOOM, and Multi-Asset Finance — each pillar receives identical 1/7 weight.
3. **Strict Zero-Leak Three-Way Split:** Deterministic SHA-256 canonical-base partitioning (`dev_fast`, `dev_confirm`, and one-shot `sealed_lockbox`) ensuring zero cross-split overlap across sampling frequencies.
4. **Strict Failure Penalties & Formal Inference:** Any crash, timeout, or NaN/Inf receives a 100x penalty ratio (no silent drops). Every table reports **10,000-draw paired/cluster bootstrap 95% CIs**, **Diebold–Mariano (DM) t-statistics with Benjamini–Hochberg FDR control**, and **2,000-draw Hansen–Lunde–Nason 95% Model Confidence Sets (MCS)**.

---

## Headline Results (UCFB v1.2)

### Track A (H = 1, 336 Complete Datasets, 7 Equal-Weight Pillars, 19 Methods)

![Track A Forest Plot](paper/figures/fig1_track_a_forest.png)

| Rank | Method | rel WIS (7-Pillar) | 95% Bootstrap CI | DM t vs Split | BH-FDR p | 95% MCS p | W/L vs Split | cov95 | Faults | Med Wall (s) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **ConformalAutoForecast** | **0.6349** | [0.5715, 0.6976] | -9.29 | 3.75e-17 | **1.0000** | 299/37 | **0.951** | 0 | **0.26** |
| **2** | **ConformalAutoARIMA** | **0.6404** | [0.5756, 0.7049] | -9.01 | 1.41e-16 | **0.9080** | 296/40 | **0.952** | 0 | **0.26** |
| **3** | **ConformalAutoETS** | **0.6550** | [0.5920, 0.7179] | -8.52 | 3.37e-15 | **0.9080** | 300/36 | 0.938 | 0 | **0.19** |
| **4** | **CEP_C6_dfece1f** | **0.6601** | [0.5879, 0.7345] | -8.44 | 4.28e-15 | **0.9080** | 274/62 | **0.949** | 0 | 117.52 |
| 5 | **CSP_Ultra (v1.0.1)** | **0.6627** | [0.5847, 0.7509] | -8.40 | 4.63e-15 | **0.9080** | 295/41 | 0.962 | 1* | 4.42 |
| **6** | **ConformalAutoMFLES** | **0.6674** | [0.5993, 0.7345] | -8.10 | 2.63e-14 | **0.4095** | 276/60 | **0.951** | 0 | **0.24** |
| **7** | **ConformalAutoTheta** | **0.6724** | [0.6055, 0.7395] | -7.79 | 1.75e-13 | **0.2390** | 284/52 | **0.953** | 0 | **0.22** |
| 8 | **CSP_Plus (v1.0.1)** | **0.6858** | [0.6201, 0.7524] | -7.85 | 1.24e-13 | **0.2130** | 269/67 | 0.971 | 0 | 0.80 |
| 9 | ConformalAutoTBATS | 0.7032 | [0.6356, 0.7710] | -6.75 | 9.66e-11 | 0.0045 | 258/78 | **0.952** | 0 | **0.22** |
| 10 | CSP (v1.0.1) | 0.7340 | [0.6585, 0.8100] | -6.11 | 3.27e-09 | 0.0010 | 180/156 | 0.946 | 0 | 0.32 |
| 11 | BCACI_clip | 0.8297 | [0.7880, 0.8703] | -6.67 | 1.45e-10 | 0.0000 | 257/79 | 0.946 | 0 | 0.49 |
| 12 | RCI | 0.8574 | [0.8208, 0.8916] | -7.50 | 1.02e-12 | 0.0000 | 298/38 | 0.934 | 0 | 0.23 |
| 13 | EnbPI_Ridge | 0.8618 | [0.8232, 0.8979] | -6.22 | 1.94e-09 | 0.0000 | 286/50 | 0.938 | 0 | 0.29 |
| 14 | AgACI_EnbPI | 0.8749 | [0.8271, 0.9257] | -5.45 | 1.12e-07 | 0.0010 | 285/51 | 0.937 | 0 | 5.21 |
| 15 | DtACI | 0.8761 | [0.8467, 0.9041] | -8.12 | 2.63e-14 | 0.0000 | 268/68 | 0.924 | 0 | 1.10 |
| 16 | RollingOriginCP | 0.8847 | [0.8550, 0.9135] | -7.38 | 2.10e-12 | 0.0000 | 235/101 | 0.897 | 0 | 0.85 |
| 17 | Laplace_skaters | 0.9161 | [0.8343, 1.0105] | -2.56 | 1.08e-02 | 0.0000 | 192/144 | 0.950 | 0 | 9.23 |
| 18 | WeightedConformal | 0.9690 | [0.9561, 0.9806] | -3.40 | 8.13e-04 | 0.0000 | 149/183 | 0.915 | 0 | 0.07 |
| 19 | SplitConformal | 1.0000 | [1.0000, 1.0000] | 0.00 | 1.00e+00 | 0.0000 | 0/0 | 0.915 | 0 | 0.08 |

\*Resolved in `CSP v1.1.0` (`project_tycho` rel WIS 0.3499, cov95 0.964, 0 faults), lifting `CSP_Ultra v1.1.0` to 0.6424 on `sealed_lockbox`. On `sealed_lockbox` (128 units), `ConformalAuto*` sweeps #1–#5 (`ConformalAutoForecast` 0.6156, `ConformalAutoARIMA` 0.6265, `ConformalAutoETS` 0.6368, `ConformalAutoTheta` 0.6403, `ConformalAutoMFLES` 0.6430), while `CEP_C6_dfece1f` stays in the 95% MCS (`0.6938`, `cov95=0.950`, `0` faults).

---

### Track B (H > 1, 242 Complete Datasets / 2,534 Matched Windows vs Laplace 0.17.0, 14 Methods)

![Dual-Horizon Pareto and Calibration](paper/figures/fig3_dual_horizon_pareto.png)

| Rank | Method | all rel CRPS | all rel MSIS | 95% MCS p | all cov95 | sealed_lockbox CRPS | sealed_lockbox MSIS | sealed_lockbox cov95 | Med Wall (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **CEP_C6_dfece1f** | **0.5960** | **0.5842** | **1.0000** | 0.918 | **0.5464** | 0.5507 | 0.934 | **0.030** |
| **2** | **CEP_C4_d92c2fa** | **0.5965** | **0.5845** | **0.4295** | 0.918 | **0.5462** | 0.5490 | 0.935 | 0.096 |
| 3 | ConformalAutoETS | 0.6483 | 0.7086 | 0.0305 | **0.930** | **0.6055** | 0.6409 | **0.952** | 0.278 |
| 4 | ConformalAutoARIMA | 0.6617 | 0.6475 | 0.0305 | 0.896 | **0.6272** | 0.5822 | 0.921 | **0.032** |
| 5 | ConformalAutoForecast | 0.6693 | 0.6266 | 0.0305 | 0.908 | **0.6123** | 0.5551 | 0.937 | 0.133 |
| 6 | ConformalAutoTBATS | 0.6719 | 0.6272 | 0.0305 | 0.886 | **0.6036** | **0.5379** | 0.923 | **0.040** |
| 7 | CSP_Ultra v1.1.0 (Direct) | 0.6875 | 0.6721 | 0.0305 | 0.896 | 0.6386 | 0.5877 | 0.929 | 0.290 |
| 8 | CSP_Plus v1.1.0 (Direct) | 0.6909 | 0.6757 | 0.0275 | 0.896 | 0.6425 | 0.5920 | 0.928 | 0.260 |
| 9 | ConformalAutoTheta | 0.7090 | 0.6553 | 0.0135 | 0.891 | 0.6518 | 0.5854 | 0.922 | **0.030** |
| 10 | CSP_Ultra v1.0.1 (Rec.) | 0.7091 | 1.1250 | 0.0275 | 0.622 | 0.6593 | 0.9857 | 0.667 | 0.204 |
| 11 | CSP_Plus v1.0.1 (Rec.) | 0.7216 | 1.0322 | 0.0135 | 0.678 | 0.6755 | 0.9107 | 0.715 | 0.126 |
| 12 | CSP (native direct) | 0.7333 | 0.7390 | 0.0135 | 0.876 | 0.6649 | 0.6730 | 0.907 | **0.030** |
| 13 | ConformalAutoMFLES | 0.7381 | 0.7485 | 0.0015 | 0.870 | 0.6642 | 0.6465 | 0.913 | 0.047 |
| 14 | Laplace_0.17.0 | 1.0000 | 1.0000 | 0.0000 | 0.956 | 1.0000 | 1.0000 | 0.958 | 2.591 |

---

## Repository Layout

```text
ucfb/
├── ucfb/
│   ├── score_ucfb.py                # Equal-weight 7-pillar & matched-window aggregator
│   └── stats_and_tables.py          # 10,000-draw bootstrap CIs, BH-FDR DM & 2,000-draw MCS
├── results/
│   ├── ucfb_v1_formal_stats.json    # Frozen UCFB v1 baseline stats
│   ├── ucfb_v1_1_cfv031_stats.json  # UCFB v1.1 stats (18 Track A, 13 Track B methods)
│   ├── ucfb_v1_2_cepc6_stats.json   # UCFB v1.2 stats (19 Track A, 14 Track B methods; adds CEP_C6_dfece1f)
│   ├── ucfb_v1_formal_tables.md
│   ├── report_all.txt
│   ├── report_sealed_lockbox.txt
│   └── v110_lockbox_summary.json
└── paper/
    ├── UCFB_v1_Preprint.pdf
    ├── UCFB_v1_Preprint.tex
    ├── make_figures.py
    └── figures/                     # 4 publication-grade 300-DPI vector figures
```

## Quick Start & Figure Reproduction

```bash
pip install -e .
python paper/make_figures.py
```

## Citation

```bibtex
@article{manokhin2026ucfb,
  title   = {The Unified Conformal Forecasting Benchmark (UCFB v1.2):
             A Dual-Horizon, Seven-Pillar, Zero-Leak Evaluation of
             Distribution-Free Probabilistic Time-Series Forecasters},
  author  = {Manokhin, Valery},
  year    = {2026},
  url     = {https://conformalbenchmark.org},
  note    = {UCFB v1.2 Release (Frozen v1 Splits: Track A 336 datasets / 19 methods; Track B 242 datasets / 2,534 windows / 14 methods)}
}
```
