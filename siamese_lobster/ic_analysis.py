from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .experiment import load_training_artifact

_SUPPORTED_SPLITS = {"train", "val", "test"}


def load_signal_frame(
    artifact_path: str | Path,
    split_name: str = "test",
) -> pd.DataFrame:
    """Load one saved split from a checkpoint artifact as a tidy signal dataframe."""

    artifact = load_training_artifact(artifact_path, map_location="cpu")
    return build_signal_frame(artifact, split_name=split_name)


def build_signal_frame(
    artifact: dict,
    split_name: str = "test",
) -> pd.DataFrame:
    """
    Convert one artifact split into a dataframe with timestamps, signal, and realized target.

    Newer checkpoints contain train/validation/test predictions. Older checkpoints may only
    expose test predictions, so requesting train/val on those older artifacts will raise.
    """

    if split_name not in _SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split_name={split_name!r}. Allowed values: {sorted(_SUPPORTED_SPLITS)}.")

    results = artifact["results"]
    metadata = results["metadata"]
    targets = artifact.get(f"{split_name}_targets")
    if targets is None:
        raise ValueError(f"The artifact does not contain saved {split_name} targets.")

    predictions = artifact.get(f"{split_name}_predictions")
    if predictions is None and split_name == "test":
        predictions = artifact.get("test_predictions")
    if predictions is None:
        raise ValueError(
            f"The artifact does not contain saved {split_name} predictions. "
            "Retrain the model with the latest code to analyze this split."
        )

    timestamps = artifact.get(f"{split_name}_timestamps")
    dataset_ids = artifact.get(f"{split_name}_dataset_ids")
    if dataset_ids is None:
        fallback_label = metadata.get("dataset_labels", [f"combined_{split_name}"])
        dataset_label = fallback_label[0] if len(fallback_label) == 1 else f"combined_{split_name}"
        dataset_ids = [dataset_label] * len(targets)

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps) if timestamps is not None else pd.Series(pd.NaT, index=np.arange(len(targets))),
            "dataset_id": pd.Series(dataset_ids, dtype="string"),
            "target": np.asarray(targets, dtype=np.float32),
            "signal": np.asarray(predictions, dtype=np.float32),
        }
    )
    frame["split"] = split_name
    frame["ticker"] = frame["dataset_id"].str.split("_").str[0]
    frame["abs_target"] = frame["target"].abs()
    frame["signal_abs"] = frame["signal"].abs()
    frame["error"] = frame["signal"] - frame["target"]
    frame["abs_error"] = frame["error"].abs()
    return frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def compute_ic(signal: pd.Series | np.ndarray, target: pd.Series | np.ndarray, method: str = "spearman") -> float:
    """Compute Pearson or Spearman information coefficient between signal and target."""

    signal_series = pd.Series(np.asarray(signal, dtype=np.float64))
    target_series = pd.Series(np.asarray(target, dtype=np.float64))
    valid = signal_series.notna() & target_series.notna()
    signal_series = signal_series.loc[valid]
    target_series = target_series.loc[valid]

    if len(signal_series) < 2:
        return float("nan")

    if method == "pearson":
        if float(signal_series.std(ddof=0)) <= 0.0 or float(target_series.std(ddof=0)) <= 0.0:
            return float("nan")
        return float(signal_series.corr(target_series, method="pearson"))
    if method == "spearman":
        if signal_series.nunique(dropna=True) < 2 or target_series.nunique(dropna=True) < 2:
            return float("nan")
        return float(signal_series.corr(target_series, method="spearman"))

    raise ValueError(f"Unsupported method={method!r}. Allowed values are 'pearson' and 'spearman'.")


def compute_ic_summary(frame: pd.DataFrame) -> pd.Series:
    """Summarize one signal frame with IC and basic signal/target diagnostics."""

    if frame.empty:
        return pd.Series(dtype="float64")

    quantile_table = compute_quantile_return_table(frame, n_quantiles=5)
    top_bottom_spread = float("nan")
    if not quantile_table.empty:
        top_bottom_spread = float(
            quantile_table.loc[quantile_table["quantile"] == quantile_table["quantile"].max(), "target_mean"].iloc[0]
            - quantile_table.loc[quantile_table["quantile"] == quantile_table["quantile"].min(), "target_mean"].iloc[0]
        )

    return pd.Series(
        {
            "rows": int(len(frame)),
            "pearson_ic": compute_ic(frame["signal"], frame["target"], method="pearson"),
            "spearman_ic": compute_ic(frame["signal"], frame["target"], method="spearman"),
            "signal_mean": float(frame["signal"].mean()),
            "signal_std": float(frame["signal"].std(ddof=0)),
            "target_mean": float(frame["target"].mean()),
            "target_std": float(frame["target"].std(ddof=0)),
            "signal_target_cov": float(np.cov(frame["signal"], frame["target"], ddof=0)[0, 1]) if len(frame) > 1 else float("nan"),
            "top_bottom_quantile_spread": top_bottom_spread,
            "share_positive_signal": float((frame["signal"] > 0).mean()),
            "share_positive_target": float((frame["target"] > 0).mean()),
        }
    )


def compute_grouped_ic_summary(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute IC summary per group such as ticker or dataset_id."""

    if group_col not in frame.columns:
        raise KeyError(f"{group_col!r} is not present in the signal frame.")

    grouped = frame.groupby(group_col, dropna=False).apply(compute_ic_summary)
    return grouped.sort_values(["spearman_ic", "pearson_ic"])


def add_signal_quantiles(frame: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Add stable signal quantile labels using percentile ranks to avoid qcut duplicate-edge issues."""

    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2.")

    quantiled = frame.copy()
    rank_pct = quantiled["signal"].rank(method="average", pct=True)
    quantiled["signal_quantile"] = np.clip(np.ceil(rank_pct * n_quantiles), 1, n_quantiles).astype(int)
    return quantiled


def compute_quantile_return_table(frame: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Aggregate realized targets by signal quantile."""

    quantiled = add_signal_quantiles(frame, n_quantiles=n_quantiles)
    grouped = (
        quantiled.groupby("signal_quantile", dropna=False)
        .agg(
            rows=("target", "size"),
            signal_mean=("signal", "mean"),
            target_mean=("target", "mean"),
            target_std=("target", "std"),
        )
        .reset_index()
        .rename(columns={"signal_quantile": "quantile"})
    )
    return grouped


def compute_top_bottom_spread(frame: pd.DataFrame, n_quantiles: int = 5) -> pd.Series:
    """Summarize the realized-target spread between the highest and lowest signal buckets."""

    quantile_table = compute_quantile_return_table(frame, n_quantiles=n_quantiles)
    if quantile_table.empty:
        return pd.Series(dtype="float64")

    bottom = quantile_table.loc[quantile_table["quantile"] == quantile_table["quantile"].min()].iloc[0]
    top = quantile_table.loc[quantile_table["quantile"] == quantile_table["quantile"].max()].iloc[0]
    spread = float(top["target_mean"] - bottom["target_mean"])
    return pd.Series(
        {
            "n_quantiles": int(n_quantiles),
            "bottom_quantile": int(bottom["quantile"]),
            "top_quantile": int(top["quantile"]),
            "bottom_rows": int(bottom["rows"]),
            "top_rows": int(top["rows"]),
            "bottom_signal_mean": float(bottom["signal_mean"]),
            "top_signal_mean": float(top["signal_mean"]),
            "bottom_target_mean": float(bottom["target_mean"]),
            "top_target_mean": float(top["target_mean"]),
            "top_bottom_spread": spread,
        }
    )


def compute_long_short_table(
    frame: pd.DataFrame,
    n_quantiles: int = 5,
    bucket_size: int = 5_000,
    group_col: str | None = None,
    min_bucket_rows: int = 100,
) -> pd.DataFrame:
    """
    Approximate a long-short signal portfolio over chronological event buckets.

    For each bucket, we rank by signal, go long the top signal quantile, short the
    bottom signal quantile, and record the realized target spread.
    """

    if bucket_size <= 1:
        raise ValueError("bucket_size must be greater than 1.")
    if min_bucket_rows <= 1:
        raise ValueError("min_bucket_rows must be greater than 1.")
    if group_col is not None and group_col not in frame.columns:
        raise KeyError(f"{group_col!r} is not present in the signal frame.")

    ordered = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    groups = [("__all__", ordered)] if group_col is None else ordered.groupby(group_col, dropna=False, sort=True)

    rows: list[dict[str, object]] = []
    for group_name, group in groups:
        group = group.reset_index(drop=True)
        group["bucket_id"] = np.arange(len(group)) // int(bucket_size)

        for bucket_id, bucket in group.groupby("bucket_id", sort=True):
            if len(bucket) < min_bucket_rows:
                continue

            quantiled = add_signal_quantiles(bucket, n_quantiles=n_quantiles)
            short = quantiled[quantiled["signal_quantile"] == 1]
            long = quantiled[quantiled["signal_quantile"] == n_quantiles]
            if len(short) == 0 or len(long) == 0:
                continue

            long_target_mean = float(long["target"].mean())
            short_target_mean = float(short["target"].mean())
            spread = long_target_mean - short_target_mean
            row = {
                "group": group_name,
                "bucket_id": int(bucket_id),
                "rows": int(len(bucket)),
                "start_timestamp": bucket["timestamp"].iloc[0],
                "end_timestamp": bucket["timestamp"].iloc[-1],
                "short_rows": int(len(short)),
                "long_rows": int(len(long)),
                "short_signal_mean": float(short["signal"].mean()),
                "long_signal_mean": float(long["signal"].mean()),
                "short_target_mean": short_target_mean,
                "long_target_mean": long_target_mean,
                "long_short_spread": spread,
                "is_positive": bool(spread > 0.0),
            }
            rows.append(row)

    return pd.DataFrame(rows)


def compute_long_short_summary(table: pd.DataFrame) -> pd.Series:
    """Summarize a long-short table with stability and hit-rate diagnostics."""

    if table.empty:
        return pd.Series(dtype="float64")

    spreads = table["long_short_spread"].astype(float)
    mean_spread = float(spreads.mean())
    std_spread = float(spreads.std(ddof=0))
    bucket_count = int(len(spreads))
    sharpe_like = mean_spread / std_spread if std_spread > 0.0 else float("nan")
    t_stat = mean_spread / (std_spread / np.sqrt(bucket_count)) if std_spread > 0.0 else float("nan")
    return pd.Series(
        {
            "bucket_count": bucket_count,
            "mean_long_short_spread": mean_spread,
            "median_long_short_spread": float(spreads.median()),
            "std_long_short_spread": std_spread,
            "hit_rate": float((spreads > 0.0).mean()),
            "sharpe_like_per_bucket": sharpe_like,
            "t_stat": t_stat,
            "cumulative_long_short_spread": float(spreads.sum()),
            "worst_bucket_spread": float(spreads.min()),
            "best_bucket_spread": float(spreads.max()),
        }
    )


def compute_grouped_long_short_summary(table: pd.DataFrame, group_col: str = "group") -> pd.DataFrame:
    """Compute long-short summary per group, usually ticker."""

    if table.empty:
        return pd.DataFrame()
    if group_col not in table.columns:
        raise KeyError(f"{group_col!r} is not present in the long-short table.")

    return table.groupby(group_col, dropna=False).apply(compute_long_short_summary)


def compute_bucketed_ic(
    frame: pd.DataFrame,
    bucket_size: int = 5_000,
    methods: Iterable[str] = ("pearson", "spearman"),
) -> pd.DataFrame:
    """
    Compute IC over sequential event buckets to study time stability.

    This is lighter than a row-by-row rolling IC and works well on large event-time datasets.
    """

    if bucket_size <= 1:
        raise ValueError("bucket_size must be greater than 1.")

    ordered = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    ordered["bucket_id"] = np.arange(len(ordered)) // int(bucket_size)

    rows: list[dict[str, object]] = []
    for bucket_id, bucket in ordered.groupby("bucket_id", sort=True):
        row: dict[str, object] = {
            "bucket_id": int(bucket_id),
            "rows": int(len(bucket)),
            "start_timestamp": bucket["timestamp"].iloc[0],
            "end_timestamp": bucket["timestamp"].iloc[-1],
            "signal_mean": float(bucket["signal"].mean()),
            "target_mean": float(bucket["target"].mean()),
        }
        for method in methods:
            row[f"{method}_ic"] = compute_ic(bucket["signal"], bucket["target"], method=method)
        rows.append(row)

    return pd.DataFrame(rows)
