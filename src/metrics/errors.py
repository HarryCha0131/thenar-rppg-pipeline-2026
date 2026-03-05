from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred))) if len(y_true) > 0 else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return (
        float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        if len(y_true) > 0
        else float("nan")
    )


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-6
    return (
        float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))))
        if len(y_true) > 0
        else float("nan")
    )
