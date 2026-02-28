from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass
class MinMaxScalerState:
    """State for manual min-max scaling."""

    mins: pd.Series
    maxs: pd.Series
    columns: list[str]


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def add_temporal_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add day-of-week and month features."""
    _validate_columns(df, [date_col])
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out["day_of_week"] = out[date_col].dt.dayofweek
    out["month"] = out[date_col].dt.month
    return out


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "sales",
    group_cols: Optional[list[str]] = None,
    lags: tuple[int, ...] = (1, 7, 30),
) -> pd.DataFrame:
    """Add lag features based on previous observations."""
    if group_cols is None:
        group_cols = ["store", "item"]
    _validate_columns(df, [target_col, *group_cols, "date"])

    out = df.copy().sort_values([*group_cols, "date"])
    grouped = out.groupby(group_cols)[target_col]
    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "sales",
    group_cols: Optional[list[str]] = None,
    windows: tuple[int, ...] = (7, 30),
) -> pd.DataFrame:
    """
    Add trailing moving averages with one-step shift to avoid leakage.
    """
    if group_cols is None:
        group_cols = ["store", "item"]
    _validate_columns(df, [target_col, *group_cols, "date"])

    out = df.copy().sort_values([*group_cols, "date"])
    for window in windows:
        out[f"roll_mean_{window}"] = out.groupby(group_cols)[target_col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )
    return out


def fit_minmax_scaler(df: pd.DataFrame, feature_cols: list[str]) -> MinMaxScalerState:
    """Fit min-max statistics on training features."""
    _validate_columns(df, feature_cols)
    mins = df[feature_cols].min()
    maxs = df[feature_cols].max()
    return MinMaxScalerState(mins=mins, maxs=maxs, columns=feature_cols)


def transform_minmax(df: pd.DataFrame, scaler: MinMaxScalerState) -> pd.DataFrame:
    """Apply [0, 1] scaling with safe handling for constant columns."""
    _validate_columns(df, scaler.columns)
    out = df.copy()

    denom = scaler.maxs - scaler.mins
    denom = denom.mask(denom == 0, 1.0)
    out[scaler.columns] = (out[scaler.columns] - scaler.mins) / denom
    out[scaler.columns] = out[scaler.columns].clip(0.0, 1.0)
    return out


def preprocess_train(
    df: pd.DataFrame,
    drop_na: bool = True,
    scale_target: bool = False,
) -> tuple[pd.DataFrame, MinMaxScalerState]:
    """
    Build training features:
    1) lags: 1, 7, 30
    2) rolling means: 7, 30
    3) temporal: day_of_week, month
    4) min-max scaling in [0, 1]
    """
    _validate_columns(df, ["date", "store", "item", "sales"])

    out = add_temporal_features(df)
    out = add_lag_features(out)
    out = add_rolling_features(out)

    feature_cols = [
        "store",
        "item",
        "day_of_week",
        "month",
        "lag_1",
        "lag_7",
        "lag_30",
        "roll_mean_7",
        "roll_mean_30",
    ]
    if scale_target:
        feature_cols = [*feature_cols, "sales"]

    if drop_na:
        out = out.dropna().reset_index(drop=True)
    else:
        out = out.fillna(0.0)

    scaler = fit_minmax_scaler(out, feature_cols)
    out = transform_minmax(out, scaler)
    return out, scaler


def preprocess_test(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    scaler: MinMaxScalerState,
    drop_na: bool = True,
) -> pd.DataFrame:
    """
    Build test features by concatenating train + test to compute history-based
    lag/rolling features, then applying train-fitted min-max scaling.
    """
    _validate_columns(test_df, ["date", "store", "item"])
    _validate_columns(train_df, ["date", "store", "item", "sales"])

    history = train_df.copy()
    future = test_df.copy()
    future["sales"] = np.nan

    merged = pd.concat([history, future], ignore_index=True, sort=False)
    merged = add_temporal_features(merged)
    merged = add_lag_features(merged)
    merged = add_rolling_features(merged)

    out = merged[merged["sales"].isna()].copy()
    out = out.drop(columns=["sales"])

    if drop_na:
        out = out.dropna().reset_index(drop=True)
    else:
        out = out.fillna(0.0)

    test_cols = [col for col in scaler.columns if col in out.columns]
    test_scaler = MinMaxScalerState(
        mins=scaler.mins[test_cols],
        maxs=scaler.maxs[test_cols],
        columns=test_cols,
    )
    out = transform_minmax(out, test_scaler)
    return out


def create_lstm_sequences(
    df: pd.DataFrame,
    sequence_length: int = 30,
    feature_cols: Optional[list[str]] = None,
    target_col: str = "sales",
    group_cols: Optional[list[str]] = None,
    return_tensors: bool = True,
):
    """
    Create sliding-window sequences per group for one-step-ahead forecasting.

    Returns:
    - X shape: (num_samples, sequence_length, num_features)
    - y shape: (num_samples,)
    """
    if group_cols is None:
        group_cols = ["store", "item"]
    if feature_cols is None:
        feature_cols = [
            "store",
            "item",
            "day_of_week",
            "month",
            "lag_1",
            "lag_7",
            "lag_30",
            "roll_mean_7",
            "roll_mean_30",
        ]

    _validate_columns(df, [*group_cols, "date", *feature_cols, target_col])
    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1")

    ordered = df.copy().sort_values([*group_cols, "date"]).reset_index(drop=True)

    X_list: list[np.ndarray] = []
    y_list: list[float] = []

    for _, group in ordered.groupby(group_cols, sort=False):
        features = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group[target_col].to_numpy(dtype=np.float32)

        if len(group) <= sequence_length:
            continue

        for end_idx in range(sequence_length, len(group)):
            start_idx = end_idx - sequence_length
            X_list.append(features[start_idx:end_idx])
            y_list.append(targets[end_idx])

    if not X_list:
        raise ValueError(
            "No sequences were created. Try lowering sequence_length or using more data."
        )

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    if not return_tensors:
        return X, y

    import torch

    return torch.from_numpy(X), torch.from_numpy(y)


def create_lstm_sequences_multihorizon(
    df: pd.DataFrame,
    sequence_length: int = 30,
    horizon: int = 90,
    feature_cols: Optional[list[str]] = None,
    target_col: str = "sales",
    group_cols: Optional[list[str]] = None,
    return_tensors: bool = True,
):
    """
    Create sliding-window sequences per group for multi-step forecasting.

    Returns:
    - X shape: (num_samples, sequence_length, num_features)
    - y shape: (num_samples, horizon)
    """
    if group_cols is None:
        group_cols = ["store", "item"]
    if feature_cols is None:
        feature_cols = [
            "store",
            "item",
            "day_of_week",
            "month",
            "lag_1",
            "lag_7",
            "lag_30",
            "roll_mean_7",
            "roll_mean_30",
        ]

    _validate_columns(df, [*group_cols, "date", *feature_cols, target_col])
    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    ordered = df.copy().sort_values([*group_cols, "date"]).reset_index(drop=True)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    min_needed = sequence_length + horizon
    for _, group in ordered.groupby(group_cols, sort=False):
        features = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group[target_col].to_numpy(dtype=np.float32)

        if len(group) < min_needed:
            continue

        last_start = len(group) - horizon
        for end_idx in range(sequence_length, last_start + 1):
            start_idx = end_idx - sequence_length
            X_list.append(features[start_idx:end_idx])
            y_list.append(targets[end_idx : end_idx + horizon])

    if not X_list:
        raise ValueError(
            "No sequences were created. Try lowering sequence_length/horizon or using more data."
        )

    X = np.stack(X_list).astype(np.float32)
    y = np.stack(y_list).astype(np.float32)

    if not return_tensors:
        return X, y

    import torch

    return torch.from_numpy(X), torch.from_numpy(y)


def split_train_valid(
    X,
    y,
    train_ratio: float = 0.8,
):
    """
    Split features/targets into train and validation sets.

    This keeps order (no shuffle), which is preferred for time series.
    Works with NumPy arrays and PyTorch tensors.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples")

    split_idx = int(len(X) * train_ratio)
    if split_idx <= 0 or split_idx >= len(X):
        raise ValueError("Split produced an empty train or validation set")

    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_valid = X[split_idx:]
    y_valid = y[split_idx:]
    return X_train, X_valid, y_train, y_valid
