from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .data import (
    apply_event_sampling_rule,
    describe_sampling_mode,
    load_lobster,
    resolve_lobster_file_pairs,
)
from .features import compute_target

_DEFAULT_BUCKET_LABELS = ("small", "medium", "large", "extreme")
_EPSILON = 1e-6


def build_target_weight_frame(
    data_dir: str | Path,
    tickers: Sequence[str] | None = None,
    *,
    n_levels: int = 10,
    resample_freq: str | None = None,
    event_sampling_rule: str = "all_ticks",
    price_move_threshold: float | None = None,
    price_move_threshold_mode: str = "absolute",
    keep_last_sampled_event: bool = False,
    horizon: int = 10,
    target_clip: float = 1.0,
    lookback_window: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build a tidy target dataframe for loss-weight design.

    This mirrors the experiment preprocessing closely enough for notebook work:
    we load each LOBSTER pair, optionally apply intrinsic-time sampling, compute
    the target, and concatenate all surviving rows into one analysis frame.
    """

    sources = resolve_lobster_file_pairs(
        orderbook_path=None,
        message_path=None,
        data_dir=str(data_dir),
        tickers=tuple(tickers) if tickers is not None else None,
        n_levels=n_levels,
    )

    frames: list[pd.DataFrame] = []
    source_summaries: list[dict[str, Any]] = []
    for source in sources:
        raw_lob = load_lobster(
            orderbook_path=source.orderbook_path,
            message_path=source.message_path,
            n_levels=n_levels,
            resample_freq=resample_freq,
        )
        sampled_lob, sampling_summary = apply_event_sampling_rule(
            raw_lob,
            event_sampling_rule=event_sampling_rule,
            price_move_threshold=price_move_threshold,
            price_move_threshold_mode=price_move_threshold_mode,
            keep_last_sampled_event=keep_last_sampled_event,
            horizons=(10, 20, 50, int(horizon)),
            lookback_window=lookback_window,
        )

        target = compute_target(sampled_lob, horizon=horizon, clip_value=target_clip)
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(sampled_lob.index),
                "dataset_id": pd.Series([source.label] * len(target), dtype="string"),
                "ticker": pd.Series([source.ticker] * len(target), dtype="string"),
                "target": target.to_numpy(dtype=np.float32),
            }
        )
        frame["abs_target"] = frame["target"].abs()
        frame = frame.dropna(subset=["target"]).reset_index(drop=True)
        frames.append(frame)

        source_summaries.append(
            {
                "dataset_id": source.label,
                "ticker": source.ticker,
                "rows_before_sampling": int(sampling_summary["rows_before_sampling"]),
                "rows_after_sampling": int(sampling_summary["rows_after_sampling"]),
                "retained_fraction": float(sampling_summary["retained_fraction"]),
            }
        )

    if not frames:
        raise ValueError("No target rows were produced for the requested configuration.")

    combined = pd.concat(frames, ignore_index=True)
    metadata = {
        "row_count": int(len(combined)),
        "dataset_count": int(len(source_summaries)),
        "tickers": sorted({summary["ticker"] for summary in source_summaries}),
        "sampling_mode": describe_sampling_mode(
            resample_freq=resample_freq,
            event_sampling_rule=event_sampling_rule,
            price_move_threshold=price_move_threshold,
            price_move_threshold_mode=price_move_threshold_mode,
            keep_last_sampled_event=keep_last_sampled_event,
        ),
        "source_summaries": source_summaries,
    }
    return combined, metadata


def compute_weight_group_specs(
    frame: pd.DataFrame,
    *,
    weighting_scope: str = "ticker",
    scale_quantile: float = 0.75,
    huber_delta_quantile: float = 0.75,
    piecewise_quantiles: Sequence[float] = (0.5, 0.8, 0.95),
) -> pd.DataFrame:
    """Summarize the amplitude scale used for loss weighting."""

    keyed = _attach_group_keys(frame, weighting_scope=weighting_scope)
    rows: list[dict[str, Any]] = []
    for group_name, group in keyed.groupby("weight_group", dropna=False, sort=True):
        abs_target = np.asarray(group["abs_target"], dtype=np.float32)
        rows.append(
            {
                "weight_group": str(group_name),
                "rows": int(len(group)),
                "scale": _safe_quantile(abs_target, scale_quantile),
                "huber_delta": _safe_quantile(abs_target, huber_delta_quantile),
                "piecewise_q1": _safe_quantile(abs_target, piecewise_quantiles[0]),
                "piecewise_q2": _safe_quantile(abs_target, piecewise_quantiles[1]),
                "piecewise_q3": _safe_quantile(abs_target, piecewise_quantiles[2]),
            }
        )
    return pd.DataFrame(rows).sort_values("weight_group").reset_index(drop=True)


def preview_relative_weighting(
    frame: pd.DataFrame,
    *,
    weighting_scope: str = "ticker",
    scale_quantile: float = 0.75,
    alpha: float = 1.0,
    weight_max: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preview the relative-magnitude weights used by weighted MAE / weighted Huber.

    Returns:
    - a row-level dataframe with raw and mean-normalized weights
    - a group-spec dataframe describing the target scales per group
    """

    keyed = _attach_group_keys(frame, weighting_scope=weighting_scope)
    specs = compute_weight_group_specs(
        keyed,
        weighting_scope=weighting_scope,
        scale_quantile=scale_quantile,
        huber_delta_quantile=scale_quantile,
    )
    scale_lookup = {row["weight_group"]: float(row["scale"]) for _, row in specs.iterrows()}

    preview = keyed.copy()
    preview["raw_weight"] = [
        min(weight_max, 1.0 + alpha * (abs_target / max(scale_lookup[group], _EPSILON)))
        for abs_target, group in zip(preview["abs_target"], preview["weight_group"])
    ]
    preview["normalized_weight"] = preview["raw_weight"] / max(float(preview["raw_weight"].mean()), _EPSILON)
    return preview, specs


def preview_piecewise_weighting(
    frame: pd.DataFrame,
    *,
    weighting_scope: str = "ticker",
    piecewise_quantiles: Sequence[float] = (0.5, 0.8, 0.95),
    weight_values: Sequence[float] = (1.0, 2.0, 3.0, 4.0),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Preview the piecewise amplitude buckets used by piecewise_weighted_mae.

    Returns:
    - a row-level dataframe with raw and mean-normalized weights
    - a group-spec dataframe describing the amplitude bucket edges per group
    """

    keyed = _attach_group_keys(frame, weighting_scope=weighting_scope)
    specs = compute_weight_group_specs(
        keyed,
        weighting_scope=weighting_scope,
        scale_quantile=piecewise_quantiles[1],
        huber_delta_quantile=piecewise_quantiles[1],
        piecewise_quantiles=piecewise_quantiles,
    )
    edge_lookup = {
        row["weight_group"]: np.asarray([row["piecewise_q1"], row["piecewise_q2"], row["piecewise_q3"]], dtype=np.float32)
        for _, row in specs.iterrows()
    }
    bucket_weights = np.asarray(weight_values, dtype=np.float32)

    preview = keyed.copy()
    preview["amplitude_bucket"] = ""
    raw_weights = np.ones(len(preview), dtype=np.float32)
    bucket_labels = _DEFAULT_BUCKET_LABELS[: len(bucket_weights)]

    for group_name, group in preview.groupby("weight_group", dropna=False, sort=False):
        mask = preview["weight_group"] == group_name
        edges = edge_lookup[str(group_name)]
        bucket_index = np.digitize(np.asarray(group["abs_target"], dtype=np.float32), edges, right=False)
        raw_weights[np.asarray(mask)] = bucket_weights[bucket_index]
        preview.loc[mask, "amplitude_bucket"] = [bucket_labels[index] for index in bucket_index]

    preview["raw_weight"] = raw_weights
    preview["normalized_weight"] = preview["raw_weight"] / max(float(preview["raw_weight"].mean()), _EPSILON)
    return preview, specs


def summarize_weight_preview(
    preview: pd.DataFrame,
    *,
    weight_col: str = "normalized_weight",
    bucket_quantiles: Sequence[float] = (0.5, 0.8, 0.95),
) -> pd.DataFrame:
    """Summarize how much weighting mass ends up in each amplitude bucket."""

    bucketed = add_amplitude_buckets(preview, quantiles=bucket_quantiles)
    summary = (
        bucketed.groupby("amplitude_bucket", dropna=False)
        .agg(
            rows=("target", "size"),
            target_abs_mean=("abs_target", "mean"),
            weight_mean=(weight_col, "mean"),
            total_weight=(weight_col, "sum"),
        )
        .reset_index()
    )
    summary["row_share"] = summary["rows"] / max(float(summary["rows"].sum()), _EPSILON)
    summary["weight_share"] = summary["total_weight"] / max(float(summary["total_weight"].sum()), _EPSILON)
    return summary.sort_values("amplitude_bucket").reset_index(drop=True)


def compare_piecewise_weight_schedules(
    frame: pd.DataFrame,
    schedules: dict[str, Sequence[float]],
    *,
    weighting_scope: str = "ticker",
    piecewise_quantiles: Sequence[float] = (0.5, 0.8, 0.95),
) -> pd.DataFrame:
    """
    Compare several piecewise schedules by how much loss mass they assign to each bucket.

    The normalized weights have mean 1, matching the training code's scale
    normalization, so this table is meant for relative comparison across choices.
    """

    rows: list[dict[str, Any]] = []
    for schedule_name, weight_values in schedules.items():
        preview, _ = preview_piecewise_weighting(
            frame,
            weighting_scope=weighting_scope,
            piecewise_quantiles=piecewise_quantiles,
            weight_values=weight_values,
        )
        summary = summarize_weight_preview(
            preview,
            weight_col="normalized_weight",
            bucket_quantiles=piecewise_quantiles,
        ).set_index("amplitude_bucket")

        weights = np.asarray(preview["normalized_weight"], dtype=np.float64)
        effective_sample_ratio = (weights.sum() ** 2) / max(float(np.sum(weights**2)), _EPSILON)
        effective_sample_ratio /= max(float(len(weights)), _EPSILON)

        row: dict[str, Any] = {
            "schedule": schedule_name,
            "weight_values": ",".join(str(float(value)).rstrip("0").rstrip(".") for value in weight_values),
            "mean_weight": float(weights.mean()),
            "max_normalized_weight": float(weights.max()) if len(weights) else float("nan"),
            "effective_sample_ratio": float(effective_sample_ratio),
        }
        for bucket_name in _DEFAULT_BUCKET_LABELS:
            if bucket_name in summary.index:
                row[f"{bucket_name}_row_share"] = float(summary.loc[bucket_name, "row_share"])
                row[f"{bucket_name}_weight_share"] = float(summary.loc[bucket_name, "weight_share"])
                row[f"{bucket_name}_mean_weight"] = float(summary.loc[bucket_name, "weight_mean"])
            else:
                row[f"{bucket_name}_row_share"] = 0.0
                row[f"{bucket_name}_weight_share"] = 0.0
                row[f"{bucket_name}_mean_weight"] = 0.0

        row["large_plus_extreme_weight_share"] = row["large_weight_share"] + row["extreme_weight_share"]
        row["extreme_to_row_share_ratio"] = row["extreme_weight_share"] / max(row["extreme_row_share"], _EPSILON)
        row["cli_piecewise_weight_values"] = row["weight_values"]
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["large_plus_extreme_weight_share", "extreme_weight_share"],
        ascending=False,
    ).reset_index(drop=True)


def add_amplitude_buckets(
    frame: pd.DataFrame,
    *,
    quantiles: Sequence[float] = (0.5, 0.8, 0.95),
) -> pd.DataFrame:
    """Add global amplitude buckets so the notebook can compare sample vs weight share."""

    if len(quantiles) != 3:
        raise ValueError("quantiles must contain exactly three values.")

    bucketed = frame.copy()
    edges = np.maximum.accumulate(
        np.quantile(np.asarray(bucketed["abs_target"], dtype=np.float32), quantiles).astype(np.float32)
    )
    bucket_index = np.digitize(np.asarray(bucketed["abs_target"], dtype=np.float32), edges, right=False)
    bucketed["amplitude_bucket"] = [_DEFAULT_BUCKET_LABELS[index] for index in bucket_index]
    return bucketed


def _attach_group_keys(frame: pd.DataFrame, *, weighting_scope: str) -> pd.DataFrame:
    if weighting_scope not in {"ticker", "global"}:
        raise ValueError("weighting_scope must be 'ticker' or 'global'.")

    keyed = frame.copy()
    if weighting_scope == "global":
        keyed["weight_group"] = "__global__"
    else:
        keyed["weight_group"] = keyed["ticker"].astype("string").str.upper()
    return keyed


def _safe_quantile(values: np.ndarray, quantile: float) -> float:
    if len(values) == 0:
        return 1.0
    return max(float(np.quantile(values, quantile)), _EPSILON)
