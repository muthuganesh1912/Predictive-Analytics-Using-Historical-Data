from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_forecasts(
    date_col_index,
    y_train,
    y_test,
    baseline_pred,
    sarimax_pred,
    title: str,
    out_path,
):
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    baseline_pred = np.asarray(baseline_pred)
    sarimax_pred = np.asarray(sarimax_pred)

    # Build x-axis: train length not required for test-focused plot; show full series by index
    x_test = date_col_index

    plt.figure(figsize=(12, 6))
    plt.plot(x_test, y_test, label="Actual (test)", linewidth=2)
    plt.plot(x_test, baseline_pred, label="Baseline forecast", linestyle="--")
    if sarimax_pred is not None:
        sarimax_pred_arr = np.asarray(sarimax_pred).reshape(-1)
        y_test_arr = np.asarray(y_test).reshape(-1)
        # Only plot if lengths match test horizon
        if sarimax_pred_arr.shape[0] == y_test_arr.shape[0]:
            plt.plot(x_test, sarimax_pred_arr, label="SARIMAX forecast", linestyle="-")






    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

