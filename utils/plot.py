from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def _to_1d_array(values) -> np.ndarray:
    if hasattr(values, "detach"):  # torch tensor
        values = values.detach().cpu().numpy()
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr


def plot_multihorizon_forecast(
    history_values,
    true_future_values,
    pred_future_values,
    history_index: Optional[np.ndarray] = None,
    future_index: Optional[np.ndarray] = None,
    title: str = "Multi-Horizon Forecast",
    figsize: tuple[int, int] = (12, 5),
):
    """
    Plot:
    - Blue line: actual full sequence (history + true future)
    - Orange line: predicted future horizon
    """
    history = _to_1d_array(history_values)
    true_future = _to_1d_array(true_future_values)
    pred_future = _to_1d_array(pred_future_values)

    if len(true_future) != len(pred_future):
        raise ValueError("true_future_values and pred_future_values must have same length")

    h_len = len(history)
    f_len = len(true_future)

    if history_index is None:
        history_index = np.arange(h_len)
    if future_index is None:
        future_index = np.arange(h_len, h_len + f_len)

    full_actual_index = np.concatenate([history_index, future_index])
    full_actual_values = np.concatenate([history, true_future])

    plt.figure(figsize=figsize)
    plt.plot(full_actual_index, full_actual_values, color="tab:blue", label="Actual")
    plt.plot(future_index, pred_future, color="tab:orange", label="Predicted")
    plt.axvline(x=history_index[-1], color="gray", linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_sample_prediction(
    y_true,
    y_pred,
    sample_idx: int = 0,
    history_values=None,
    title: Optional[str] = None,
):
    """
    Convenience wrapper when y_true/y_pred are shaped (num_samples, horizon).
    If history_values is provided, this uses plot_multihorizon_forecast.
    """
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()

    true_future = np.asarray(y_true)[sample_idx].reshape(-1)
    pred_future = np.asarray(y_pred)[sample_idx].reshape(-1)

    if history_values is None:
        x = np.arange(len(true_future))
        plt.figure(figsize=(10, 4))
        plt.plot(x, true_future, color="tab:blue", label="Actual Future")
        plt.plot(x, pred_future, color="tab:orange", label="Predicted Future")
        plt.title(title or f"Forecast Sample {sample_idx}")
        plt.xlabel("Horizon Step")
        plt.ylabel("Sales")
        plt.legend()
        plt.tight_layout()
        plt.show()
        return

    plot_multihorizon_forecast(
        history_values=history_values,
        true_future_values=true_future,
        pred_future_values=pred_future,
        title=title or f"Forecast Sample {sample_idx}",
    )
