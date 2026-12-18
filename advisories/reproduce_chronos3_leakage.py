#!/usr/bin/env python3
"""
Minimal, deterministic counterfactual proof of cross-batch future leakage
under the default cross_learning=True setting in chronos-forecasting==3.0.0.

Test 1 (2-row counterfactual perturbation):
  - Row 0 predicts y[80] from context y[:80].
  - Row 1 predicts y[81] from context y[:81] (which ends with y[80]).
  - We run two calls where Row 0's input y[:80] is BIT-FOR-BIT IDENTICAL,
    and ONLY the future value y[80] appended to Row 1 is perturbed (+50 vs -50).
  - Under default cross_learning=True, Row 0's forecast for y[80] shifts
    dramatically in the exact direction of the counterfactual future target!
  - Under cross_learning=False, Row 0's forecast is bit-exact invariant (max|diff| = 0.0).

Test 2 (100-origin rolling-origin random walk — impossible to beat naive walk!):
  - A pure i.i.d. Gaussian random walk y[t] = y[t-1] + eps[t], eps[t] ~ N(0, 1).
  - By martingale theory, the Bayes-optimal 1-step MAE is E|N(0,1)| = sqrt(2/pi) ~= 0.7979.
  - No causal model in the universe can systematically beat ~0.798 MAE on a random walk.
  - Watch default Chronos3Pipeline.predict_quantiles(batched_origins) crush the
    theoretical Bayes limit when origins are batched!
"""
from __future__ import annotations

import numpy as np
import torch
import chronos
from chronos import Chronos3Pipeline


def main() -> None:
    print(f"chronos-forecasting version: {chronos.__version__}")
    print(f"torch version: {torch.__version__}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map=device, dtype=torch.float32)

    # --- TEST 1: 2-ROW COUNTERFACTUAL PERTURBATION ---
    rng = np.random.default_rng(42)
    base_history = np.cumsum(rng.normal(0.0, 1.0, size=80)).astype(np.float32)
    y_future_plus = float(base_history[-1] + 50.0)
    y_future_minus = float(base_history[-1] - 50.0)

    batch_plus = [base_history.copy(), np.append(base_history, y_future_plus).astype(np.float32)]
    batch_minus = [base_history.copy(), np.append(base_history, y_future_minus).astype(np.float32)]
    single_row0 = [base_history.copy()]

    # Single-origin causal reference
    _, mean_single = pipe.predict_quantiles(single_row0, prediction_length=1, cross_learning=False)
    pred_single = float(mean_single[0][0, 0])

    # Default API call (cross_learning omitted -> defaults to True in v3.0.0!)
    q_def_p, m_def_p = pipe.predict_quantiles(batch_plus, prediction_length=1)
    q_def_m, m_def_m = pipe.predict_quantiles(batch_minus, prediction_length=1)
    pred_def_p = float(m_def_p[0][0, 0])
    pred_def_m = float(m_def_m[0][0, 0])

    # Explicit cross_learning=False
    q_fix_p, m_fix_p = pipe.predict_quantiles(batch_plus, prediction_length=1, cross_learning=False)
    q_fix_m, m_fix_m = pipe.predict_quantiles(batch_minus, prediction_length=1, cross_learning=False)
    pred_fix_p = float(m_fix_p[0][0, 0])
    pred_fix_m = float(m_fix_m[0][0, 0])

    print("\n=== TEST 1: 2-ROW COUNTERFACTUAL FUTURE-TARGET PERTURBATION ===")
    print(f"Row 0 last known value y[79]               : {base_history[-1]:+.4f}")
    print(f"Single-row causal reference E[y[80]|y[:80]]: {pred_single:+.4f}")
    print(f"DEFAULT (cross_learning=True):")
    print(f"  When Row 1 contains y[80] = {y_future_plus:+.2f} -> Row 0 predicts: {pred_def_p:+.4f}")
    print(f"  When Row 1 contains y[80] = {y_future_minus:+.2f} -> Row 0 predicts: {pred_def_m:+.4f}")
    print(f"  Counterfactual leak shift |pred+ - pred-| : {abs(pred_def_p - pred_def_m):.6f}")
    print(f"  Quantile max abs diff across Row 0        : {float((q_def_p[0] - q_def_m[0]).abs().max()):.6f}")
    print(f"FIXED (cross_learning=False):")
    print(f"  When Row 1 contains y[80] = {y_future_plus:+.2f} -> Row 0 predicts: {pred_fix_p:+.4f}")
    print(f"  When Row 1 contains y[80] = {y_future_minus:+.2f} -> Row 0 predicts: {pred_fix_m:+.4f}")
    print(f"  Counterfactual leak shift |pred+ - pred-| : {abs(pred_fix_p - pred_fix_m):.6e}")
    print(f"  Max diff vs single-row causal reference   : {max(abs(pred_fix_p - pred_single), abs(pred_fix_m - pred_single)):.6e}")

    # --- TEST 2: IMPOSSIBLE MARTINGALE / RANDOM-WALK VIOLATION ---
    rng2 = np.random.default_rng(2026)
    rw = np.cumsum(rng2.normal(0.0, 1.0, size=300)).astype(np.float32)
    origins = [rw[:t] for t in range(150, 278)]  # 128 rolling origins (1 full default batch!)
    y_true = np.array([rw[t] for t in range(150, 278)], dtype=np.float64)
    naive_pred = np.array([rw[t - 1] for t in range(150, 278)], dtype=np.float64)

    _, m_rw_default = pipe.predict_quantiles(origins, prediction_length=1, batch_size=128)
    _, m_rw_causal = pipe.predict_quantiles(origins, prediction_length=1, batch_size=128, cross_learning=False)

    pred_rw_def = np.array([float(m[0, 0]) for m in m_rw_default], dtype=np.float64)
    pred_rw_fix = np.array([float(m[0, 0]) for m in m_rw_causal], dtype=np.float64)

    mae_naive = float(np.mean(np.abs(y_true - naive_pred)))
    mae_def = float(np.mean(np.abs(y_true - pred_rw_def)))
    mae_fix = float(np.mean(np.abs(y_true - pred_rw_fix)))
    # Directional accuracy of predicted increment (pred - y_{t-1}) vs true increment (y_t - y_{t-1})
    true_inc = y_true - naive_pred
    dir_def = float(np.mean(np.sign(pred_rw_def - naive_pred) == np.sign(true_inc)) * 100.0)
    dir_fix = float(np.mean(np.sign(pred_rw_fix - naive_pred) == np.sign(true_inc)) * 100.0)
    corr_def = float(np.corrcoef(pred_rw_def - naive_pred, true_inc)[0, 1])
    corr_fix = float(np.corrcoef(pred_rw_fix - naive_pred, true_inc)[0, 1])

    print("\n=== TEST 2: 128-ORIGIN PURE GAUSSIAN RANDOM WALK (MARTINGALE IMPOSSIBILITY TEST) ===")
    print(f"Theoretical Bayes-optimal MAE (E|N(0,1)|)  : 0.7979 (naive walk on this sample: {mae_naive:.4f})")
    print(f"DEFAULT (cross_learning=True)  MAE         : {mae_def:.4f} ({(mae_def/mae_naive - 1)*100:+.1f}% vs Bayes-optimal!) | DirAcc: {dir_def:.1f}% | Corr(pred_inc, true_inc): {corr_def:+.4f}")
    print(f"FIXED   (cross_learning=False) MAE         : {mae_fix:.4f} ({(mae_fix/mae_naive - 1)*100:+.1f}% vs Bayes-optimal)  | DirAcc: {dir_fix:.1f}% | Corr(pred_inc, true_inc): {corr_fix:+.4f}")


if __name__ == "__main__":
    main()
