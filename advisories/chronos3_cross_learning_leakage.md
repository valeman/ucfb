# Reproducibility & Benchmark Integrity Advisory: Silent Cross-Batch Future Leakage in `chronos-forecasting 3.0.0` (`Chronos-3`)

**Date:** December 18, 2026  
**Affected Package:** `chronos-forecasting == 3.0.0` (`amazon/chronos-3-base`, GitHub `main` commit `80265202572a65d7e397e1ad80ea9cacec8da3f8`)  
**Affected Methods:** `Chronos3Pipeline.predict()`, `Chronos3Pipeline.predict_quantiles()`, `Chronos3Pipeline.predict_df()`  
**Fix (Immediate Workaround):** Always pass `cross_learning=False` explicitly in rolling-origin, asynchronous-panel, or strict causal benchmarks.

---

## 1. Root Cause (Breaking Default Flip from `Chronos-2` → `Chronos-3`)

Between `chronos-forecasting 2.x` (`Chronos-2`) and `chronos-forecasting 3.0.0` (`Chronos-3`), the default value of `cross_learning` flipped from `False` to `True` across the inference API:

| Method | `Chronos2Pipeline` (`chronos2/pipeline.py`) | `Chronos3Pipeline` (`chronos3/pipeline.py`) |
|---|---|---|
| `predict(...)` | `cross_learning: bool = False` (L477) | **`cross_learning: bool = True` (L145)** |
| `predict_quantiles(...)` | delegates to `predict()` → **`False`** | delegates to `predict()` via `**predict_kwargs` → **`True`** (L643–709) |
| `predict_df(...)` | `cross_learning: bool = False` (L838) | **`cross_learning: bool = True` (L740)** |

When `cross_learning=True`, `_forecast()` executes:
```python
# src/chronos/chronos3/pipeline.py (lines 383–384)
if cross_learning:
    group_ids = torch.zeros_like(group_ids)
```
Inside every encoder block (`src/chronos/chronos3/layers.py`, `GroupSelfAttention`, line 432), Chronos-3 transposes `(batch, time, d) -> (time, batch, d)` and runs full bidirectional attention across all items sharing `group_id = 0` at every right-aligned patch position.

Because rolling-origin / sliding-window evaluation scripts routinely batch sequential origins `(t, t+1, ..., t+B-1)` of the same series into `predict_quantiles(windows, prediction_length=H)` — **the exact code that was 100% causal in Chronos-1, Chronos-Bolt, and Chronos-2** — row `t` now attends directly to row `t+k`'s context, which literally contains the future ground truth `y[t], ..., y[t+k-1]`.

*(Note: `predict_fev()` iterates window-by-window, so synchronous panels at a single cutoff do not leak across windows, though asynchronous panels with differing series end dates still share future macro/calendar shocks across rows when `cross_learning=True`.)*

---

## 2. Three Independent Proofs

Run [`reproduce_chronos3_leakage.py`](reproduce_chronos3_leakage.py) (`uv run --python 3.12 --with "chronos-forecasting==3.0.0" --with torch --with numpy advisories/reproduce_chronos3_leakage.py`) to verify Tests 1 and 2 locally in seconds:

### Proof 1 — 2-Row Counterfactual Future-Target Perturbation
Row 0's input `y[:80]` (last known value `y[79] = +2.0577`, single-row causal forecast `+2.0347`) is **bit-for-bit identical** across two calls; only the future value `y[80]` appended to Row 1 is perturbed (`+52.06` vs `-47.94`):

| Setting | Row 0 Forecast (`y[80] = +52.06` in Row 1) | Row 0 Forecast (`y[80] = -47.94` in Row 1) | Leak Shift `|Δ|` |
|---|---:|---:|---:|
| **Default (`cross_learning=True`)** | **`+34.7257`** | **`-36.4852`** | **`71.2109`** |
| **Fixed (`cross_learning=False`)** | `+2.0347` | `+2.0347` | **`0.000000`** |

### Proof 2 — 128-Origin Pure Gaussian Random Walk (Martingale Impossibility Test)
On a pure i.i.d. Gaussian random walk `y[t] = y[t-1] + eps[t]`, `eps[t] ~ N(0, 1)` (128 sequential origins in one default batch), the mathematical Bayes-optimal 1-step MAE is `E|N(0,1)| = sqrt(2/pi) ≈ 0.7979` (naive walk on this sample: `0.8338`):

| Setting | MAE | vs. Bayes-Optimal | Directional Accuracy | Corr(`pred_inc`, `true_inc`) |
|---|---:|---:|---:|---:|
| **Default (`cross_learning=True`)** | **`0.2756`** | **`-66.9%` (impossible!)** | **`90.6%`** | **`+0.9498`** |
| **Fixed (`cross_learning=False`)** | `0.8330` | `-0.1%` | `51.6%` (chance) | `+0.1069` |

### Proof 3 — 208 Real-World Datasets Across 7 Domain Pillars (UCFB Dev Corpus)
Across 208 real-world datasets (`206` non-zero MAE) from the Unified Conformal Forecasting Benchmark (UCFB):
- **187 / 206 datasets (90.8%)** artificially improve under default `cross_learning=True`.
- **103 / 206 (50.0%)** suffer a **`>50%` fake MAE collapse**; **45 / 206 (21.8%)** suffer **`>80%`**.
- **7-Pillar WIS drops `-55.7%`** (`0.3532 -> 0.1563`); **Geometric-mean MAE drops `-58.1%`**.
- **Multi-Asset Finance Pillar (P7, 37 real stocks/ETFs/FX/crypto):** Geometric-mean MAE collapses **`-79.9%`**:
  - `XRP`: `1.723 -> 0.1787` (**`-89.6%`**)
  - `XOM` (ExxonMobil): `1.372 -> 0.1517` (**`-88.9%`**)
  - `SOL` (Solana): `2.165 -> 0.2633` (**`-87.8%`**)
  - `MSFT` (Microsoft): `1.360 -> 0.1808` (**`-86.7%`**)
  - `USDCHF`: `0.3857 -> 0.0525` (**`-86.4%`**)
  - `NVDA` (NVIDIA): `1.705 -> 0.2359` (**`-86.2%`**)

*(Bonus platform note: on Apple Silicon MPS, `chronos/chronos3/text_layers.py:115` raises `TypeError` on `.to(torch.float64)` because MPS does not support float64; pass `device_map="cpu"` on Apple Silicon.)*

---

## 3. What Happens Once `Chronos-3` Is Evaluated Strictly Causally (`cross_learning=False`)?

In [FM-ConformalBench v1.0](https://conformalbenchmark.org/?track=fm) across **all 336 active UCFB datasets** (208 dev + 128 SHA-256 sealed lockbox, 7 equal-weight domain pillars):
1. **Training-free `CEP_C9_bc789e4` (zero GPU, zero pretraining) ranks #1 overall in point accuracy (`MASE = 0.4055`)**, beating **every evaluated Time-Series Foundation Model** (`Chronos-3-Base` `0.4368`, `TimesFM-3.0` `0.4383`, `TiRex-35M` `0.5268`, `Chronos-2` `0.5377`, `Chronos-Bolt-Base` `0.6354`) and sitting inside the **same 95% Model Confidence Set (`p = 0.2825`)** on full 11-alpha WIS.
2. **Raw `Chronos-3-Base` severely over-covers at 95%** (`99.2%` coverage, **`59.8%`** of datasets `>5 pp` off nominal). Wrapping with strictly causal Conformalized Quantile Regression (`+CQR` / `+Scaled CQR`) cuts its 95% Interval Score by **`-23.3%`** (`p = 1.25e-15`) and sealed-lockbox WIS by **`-4.7%`**, while `+Online ACI-CQR` slashes per-dataset 95% miscalibration across all 6 foundation models by **`69%–88%`**.

Full preprint & interactive 336-dataset leaderboard:
- Live Leaderboard & Diagnostics: https://conformalbenchmark.org/?track=fm
- Preprint PDF: https://conformalbenchmark.org/paper/FM_ConformalBench_v1_Preprint.pdf
