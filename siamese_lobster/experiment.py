from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .data import (
    LobsterFilePair,
    apply_event_sampling_rule,
    build_windows,
    chronological_split,
    describe_sampling_mode,
    load_lobster,
    rolling_period_index_ranges,
    resolve_lobster_file_pairs,
    standardize_features,
    validate_event_sampling_config,
)
from .features import build_feature_matrix, compute_target
from .logging_utils import RunLogger
from .losses import prepare_loss_state, validate_loss_config
from .model import SiameseCNNLSTM
from .train import evaluate_model, predict_model, train_model
from .utils import seed_everything


def _log_message(log_fn: Callable[[str], None] | None, message: str, show_progress: bool) -> None:
    if log_fn is not None:
        log_fn(message)
    elif show_progress:
        print(message)


def _show_batch_progress(config: ExperimentConfig, show_progress: bool) -> bool:
    return show_progress and getattr(config, "progress_mode", "epoch") == "batch"


def get_device() -> torch.device:
    """Select GPU when available, otherwise fall back to CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    config: ExperimentConfig,
    total_feature_dim: int,
    device: torch.device | None = None,
) -> SiameseCNNLSTM:
    """Instantiate the paper-inspired Siamese CNN-LSTM for one feature layout."""

    model = SiameseCNNLSTM(
        total_feature_dim=total_feature_dim,
        branch_channels=config.inception_channels,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        output_low=-config.target_clip,
        output_high=config.target_clip,
    )
    if device is not None:
        model = model.to(device)
    return model


def _default_rolling_period_count(config: ExperimentConfig) -> int:
    """Infer the minimum period count needed for the requested rolling procedure."""

    return (
        config.rolling_num_folds
        + config.rolling_train_periods
        + config.rolling_val_periods
        + config.rolling_test_periods
        - 1
    )


def _sampling_summary_horizons(config: ExperimentConfig) -> tuple[int, ...]:
    """Track the paper horizons plus the active training horizon in sampling summaries."""

    horizons = [10, 20, 50, int(config.horizon)]
    return tuple(dict.fromkeys(horizon for horizon in horizons if horizon > 0))


def _sampling_mode_text(config: ExperimentConfig) -> str:
    """Return a compact description of the active time/sampling pipeline."""

    return describe_sampling_mode(
        resample_freq=config.resample_freq,
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
        keep_last_sampled_event=config.keep_last_sampled_event,
    )


def _aggregate_sampling_summary(source_summaries: list[dict[str, Any]]) -> dict[str, float | int]:
    """Aggregate retained-row statistics across one multi-source run."""

    rows_before = int(sum(summary.get("rows_before_sampling", summary["raw_rows"]) for summary in source_summaries))
    rows_after = int(sum(summary.get("rows_after_sampling", summary["raw_rows"]) for summary in source_summaries))
    retained_fraction = float(rows_after / rows_before) if rows_before else 0.0
    return {
        "rows_before_sampling": rows_before,
        "rows_after_sampling": rows_after,
        "retained_fraction": retained_fraction,
    }


def _load_and_sample_source_lob(
    source: LobsterFilePair,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load one LOBSTER file pair, then optionally filter it to intrinsic price-move events."""

    raw_lob = load_lobster(
        orderbook_path=source.orderbook_path,
        message_path=source.message_path,
        n_levels=config.n_levels,
        resample_freq=config.resample_freq,
    )
    sampled_lob, sampling_summary = apply_event_sampling_rule(
        raw_lob,
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
        keep_last_sampled_event=config.keep_last_sampled_event,
        horizons=_sampling_summary_horizons(config),
        lookback_window=config.window_size,
    )
    return sampled_lob, sampling_summary


def _prepare_single_source_data(
    source: LobsterFilePair,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Load one ticker/day pair and build its standalone chronological split."""

    lob, sampling_summary = _load_and_sample_source_lob(source, config)
    features, feature_metadata = build_feature_matrix(
        lob,
        feature_set=config.feature_set,
        n_levels=config.n_levels,
        log_volume_inputs=config.log_volume_inputs,
    )
    target = compute_target(lob, horizon=config.horizon, clip_value=config.target_clip)

    x, y, timestamps = build_windows(
        feature_frame=features,
        target=target,
        window_size=config.window_size,
        max_samples=config.max_samples,
    )
    split = chronological_split(
        x=x,
        y=y,
        timestamps=timestamps,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
    )

    source_summary = {
        "dataset_label": source.label,
        "ticker": source.ticker,
        "trading_date": source.trading_date,
        "orderbook_path": source.orderbook_path,
        "message_path": source.message_path,
        "rows_before_sampling": int(sampling_summary["rows_before_sampling"]),
        "rows_after_sampling": int(sampling_summary["rows_after_sampling"]),
        "retained_fraction": float(sampling_summary["retained_fraction"]),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "raw_rows": int(len(features)),
        "window_count": int(len(x)),
        "train_count": int(len(split["train_x"])),
        "val_count": int(len(split["val_x"])),
        "test_count": int(len(split["test_x"])),
        "sampling_summary": sampling_summary,
        **feature_metadata,
    }

    return {
        "source": source,
        "split": split,
        "feature_columns": features.columns.tolist(),
        "summary": source_summary,
    }


def _prepare_single_source_rolling_data(
    source: LobsterFilePair,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Load one ticker/day pair and keep only the arrays/ranges needed to build folds on demand."""

    lob, sampling_summary = _load_and_sample_source_lob(source, config)
    features, feature_metadata = build_feature_matrix(
        lob,
        feature_set=config.feature_set,
        n_levels=config.n_levels,
        log_volume_inputs=config.log_volume_inputs,
    )
    target = compute_target(lob, horizon=config.horizon, clip_value=config.target_clip)

    x, y, timestamps = build_windows(
        feature_frame=features,
        target=target,
        window_size=config.window_size,
        max_samples=config.max_samples,
    )
    period_count = config.rolling_period_count or _default_rolling_period_count(config)
    fold_ranges = rolling_period_index_ranges(
        total=len(x),
        period_count=period_count,
        train_periods=config.rolling_train_periods,
        val_periods=config.rolling_val_periods,
        test_periods=config.rolling_test_periods,
        step=config.rolling_step,
        num_folds=config.rolling_num_folds,
    )

    first_fold = fold_ranges[0]
    source_summary = {
        "dataset_label": source.label,
        "ticker": source.ticker,
        "trading_date": source.trading_date,
        "orderbook_path": source.orderbook_path,
        "message_path": source.message_path,
        "rows_before_sampling": int(sampling_summary["rows_before_sampling"]),
        "rows_after_sampling": int(sampling_summary["rows_after_sampling"]),
        "retained_fraction": float(sampling_summary["retained_fraction"]),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "raw_rows": int(len(features)),
        "window_count": int(len(x)),
        "period_count": int(period_count),
        "fold_count": int(len(fold_ranges)),
        "train_count": int(int(first_fold["train_end"]) - int(first_fold["train_start"])),
        "val_count": int(int(first_fold["val_end"]) - int(first_fold["val_start"])),
        "test_count": int(int(first_fold["test_end"]) - int(first_fold["test_start"])),
        "sampling_summary": sampling_summary,
        **feature_metadata,
    }

    return {
        "source": source,
        "x": x,
        "y": y,
        "timestamps": timestamps,
        "fold_ranges": fold_ranges,
        "feature_columns": features.columns.tolist(),
        "summary": source_summary,
    }


def _prepare_single_source_sequence_data(
    source: LobsterFilePair,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Load one ticker/day pair and keep the full sampled rolling-window sequence unsplit."""

    lob, sampling_summary = _load_and_sample_source_lob(source, config)
    features, feature_metadata = build_feature_matrix(
        lob,
        feature_set=config.feature_set,
        n_levels=config.n_levels,
        log_volume_inputs=config.log_volume_inputs,
    )
    target = compute_target(lob, horizon=config.horizon, clip_value=config.target_clip)

    x, y, timestamps = build_windows(
        feature_frame=features,
        target=target,
        window_size=config.window_size,
        max_samples=config.max_samples,
    )
    dataset_ids = np.repeat(source.label, len(y))

    source_summary = {
        "dataset_label": source.label,
        "ticker": source.ticker,
        "trading_date": source.trading_date,
        "orderbook_path": source.orderbook_path,
        "message_path": source.message_path,
        "rows_before_sampling": int(sampling_summary["rows_before_sampling"]),
        "rows_after_sampling": int(sampling_summary["rows_after_sampling"]),
        "retained_fraction": float(sampling_summary["retained_fraction"]),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "raw_rows": int(len(features)),
        "window_count": int(len(x)),
        "sampling_summary": sampling_summary,
        **feature_metadata,
    }

    return {
        "source": source,
        "x": x,
        "y": y,
        "timestamps": timestamps,
        "dataset_ids": dataset_ids,
        "feature_columns": features.columns.tolist(),
        "summary": source_summary,
    }


def _combine_source_splits(source_bundles: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], list[str], list[dict[str, Any]]]:
    """Concatenate train/validation/test slices after splitting each source separately."""

    if not source_bundles:
        raise ValueError("At least one prepared source bundle is required.")

    feature_columns = source_bundles[0]["feature_columns"]
    for bundle in source_bundles[1:]:
        if bundle["feature_columns"] != feature_columns:
            raise ValueError("All datasets must produce the same feature layout before they can be concatenated.")

    combined: dict[str, np.ndarray] = {}
    source_summaries: list[dict[str, Any]] = [bundle["summary"] for bundle in source_bundles]

    for split_name in ("train", "val", "test"):
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        dataset_parts: list[np.ndarray] = []

        for bundle in source_bundles:
            split = bundle["split"]
            dataset_label = bundle["summary"]["dataset_label"]
            x_parts.append(split[f"{split_name}_x"])
            y_parts.append(split[f"{split_name}_y"])
            ts_parts.append(split[f"{split_name}_ts"])
            dataset_parts.append(np.repeat(dataset_label, len(split[f"{split_name}_y"])))

        combined[f"{split_name}_x"] = np.concatenate(x_parts, axis=0).astype(np.float32)
        combined[f"{split_name}_y"] = np.concatenate(y_parts, axis=0).astype(np.float32)
        combined[f"{split_name}_ts"] = np.concatenate(ts_parts, axis=0)
        combined[f"{split_name}_dataset"] = np.concatenate(dataset_parts, axis=0)

    return combined, feature_columns, source_summaries


def _combine_source_sequences(
    source_bundles: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], list[str], list[dict[str, Any]]]:
    """Concatenate full unsplit sequences across multiple prepared sources."""

    if not source_bundles:
        raise ValueError("At least one prepared source bundle is required.")

    feature_columns = source_bundles[0]["feature_columns"]
    for bundle in source_bundles[1:]:
        if bundle["feature_columns"] != feature_columns:
            raise ValueError("All datasets must produce the same feature layout before they can be concatenated.")

    combined = {
        "x": np.concatenate([bundle["x"] for bundle in source_bundles], axis=0).astype(np.float32),
        "y": np.concatenate([bundle["y"] for bundle in source_bundles], axis=0).astype(np.float32),
        "ts": np.concatenate([bundle["timestamps"] for bundle in source_bundles], axis=0),
        "dataset": np.concatenate([bundle["dataset_ids"] for bundle in source_bundles], axis=0),
    }
    source_summaries = [bundle["summary"] for bundle in source_bundles]
    return combined, feature_columns, source_summaries


def _combine_source_fold_splits(
    source_bundles: list[dict[str, Any]],
    fold_index: int,
) -> tuple[dict[str, np.ndarray], list[str], list[dict[str, Any]]]:
    """Concatenate one rolling fold across all prepared sources."""

    if not source_bundles:
        raise ValueError("At least one prepared source bundle is required.")

    feature_columns = source_bundles[0]["feature_columns"]
    for bundle in source_bundles[1:]:
        if bundle["feature_columns"] != feature_columns:
            raise ValueError("All datasets must produce the same feature layout before they can be concatenated.")

    combined: dict[str, np.ndarray] = {"fold_index": fold_index}
    source_summaries: list[dict[str, Any]] = [bundle["summary"] for bundle in source_bundles]

    for split_name in ("train", "val", "test"):
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        dataset_parts: list[np.ndarray] = []

        for bundle in source_bundles:
            fold_ranges = bundle["fold_ranges"][fold_index]
            dataset_label = bundle["summary"]["dataset_label"]
            start = int(fold_ranges[f"{split_name}_start"])
            end = int(fold_ranges[f"{split_name}_end"])
            x_slice = bundle["x"][start:end]
            y_slice = bundle["y"][start:end]
            ts_slice = bundle["timestamps"][start:end]
            x_parts.append(x_slice)
            y_parts.append(y_slice)
            ts_parts.append(ts_slice)
            dataset_parts.append(np.repeat(dataset_label, len(y_slice)))

        combined[f"{split_name}_x"] = np.concatenate(x_parts, axis=0).astype(np.float32)
        combined[f"{split_name}_y"] = np.concatenate(y_parts, axis=0).astype(np.float32)
        combined[f"{split_name}_ts"] = np.concatenate(ts_parts, axis=0)
        combined[f"{split_name}_dataset"] = np.concatenate(dataset_parts, axis=0)

    return combined, feature_columns, source_summaries


def prepare_paper_rolling_experiment_data(config: ExperimentConfig, show_progress: bool = False) -> dict[str, object]:
    """
    Build all rolling folds for the paper-style validation/train/test procedure.

    Because our current data is continuous intraday event time rather than the
    paper's multi-week snapshots, we approximate the same structure by dividing
    each ticker sequence into chronological periods and rolling:
    validation -> training -> testing
    across those periods.
    """

    validate_event_sampling_config(
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
    )
    seed_everything(config.seed)

    sources = resolve_lobster_file_pairs(
        orderbook_path=config.orderbook_path,
        message_path=config.message_path,
        data_dir=config.data_dir,
        tickers=config.tickers,
        n_levels=config.n_levels,
    )

    source_bundles: list[dict[str, Any]] = []
    source_iterator: Sequence[LobsterFilePair] | tqdm = sources
    if show_progress and len(sources) > 1:
        source_iterator = tqdm(sources, desc="Datasets", unit="dataset", leave=False)

    for source in source_iterator:
        source_bundles.append(_prepare_single_source_rolling_data(source, config))

    fold_count = int(source_bundles[0]["summary"]["fold_count"])
    for bundle in source_bundles[1:]:
        if bundle["summary"]["fold_count"] != fold_count:
            raise ValueError("All datasets must produce the same number of rolling folds.")

    sampling_totals = _aggregate_sampling_summary([bundle["summary"] for bundle in source_bundles])
    metadata = {
        "feature_columns": source_bundles[0]["feature_columns"],
        "raw_rows": int(sum(bundle["summary"]["raw_rows"] for bundle in source_bundles)),
        "window_count": int(sum(bundle["summary"]["window_count"] for bundle in source_bundles)),
        "dataset_count": int(len(source_bundles)),
        "dataset_labels": [bundle["summary"]["dataset_label"] for bundle in source_bundles],
        "tickers": sorted({bundle["summary"]["ticker"] for bundle in source_bundles}),
        "sampling_mode": _sampling_mode_text(config),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "split_strategy": "paper_rolling",
        "rolling_period_count": int(config.rolling_period_count or _default_rolling_period_count(config)),
        "rolling_train_periods": int(config.rolling_train_periods),
        "rolling_val_periods": int(config.rolling_val_periods),
        "rolling_test_periods": int(config.rolling_test_periods),
        "rolling_step": int(config.rolling_step),
        "rolling_num_folds": int(fold_count),
        "standardize_inputs": config.standardize_inputs,
        "log_volume_inputs": config.log_volume_inputs,
        "source_summaries": [bundle["summary"] for bundle in source_bundles],
        **sampling_totals,
    }

    return {
        "source_bundles": source_bundles,
        "metadata": metadata,
        "fold_count": fold_count,
    }


def materialize_paper_rolling_fold(
    prepared_bundle: dict[str, object],
    config: ExperimentConfig,
    fold_index: int,
) -> dict[str, object]:
    """Construct one combined fold on demand from the prepared rolling sources."""

    source_bundles: list[dict[str, Any]] = prepared_bundle["source_bundles"]  # type: ignore[assignment]
    base_metadata: dict[str, Any] = prepared_bundle["metadata"]  # type: ignore[assignment]

    split, feature_columns, source_summaries = _combine_source_fold_splits(source_bundles, fold_index=fold_index)

    if config.standardize_inputs:
        split, mean, std = standardize_features(split)
    else:
        mean = std = None

    return {
        "split": split,
        "normalization": {
            "standardize_inputs": config.standardize_inputs,
            "mean": mean,
            "std": std,
            "feature_mean_shape": list(mean.shape) if mean is not None else None,
            "feature_std_shape": list(std.shape) if std is not None else None,
        },
        "metadata": {
            "feature_columns": feature_columns,
            "raw_rows": base_metadata["raw_rows"],
            "window_count": base_metadata["window_count"],
            "dataset_count": base_metadata["dataset_count"],
            "dataset_labels": base_metadata["dataset_labels"],
            "tickers": base_metadata["tickers"],
            "sampling_mode": base_metadata["sampling_mode"],
            "event_sampling_rule": base_metadata["event_sampling_rule"],
            "price_move_threshold": base_metadata["price_move_threshold"],
            "price_move_threshold_mode": base_metadata["price_move_threshold_mode"],
            "keep_last_sampled_event": base_metadata["keep_last_sampled_event"],
            "rows_before_sampling": base_metadata["rows_before_sampling"],
            "rows_after_sampling": base_metadata["rows_after_sampling"],
            "retained_fraction": base_metadata["retained_fraction"],
            "split_strategy": base_metadata["split_strategy"],
            "rolling_period_count": base_metadata["rolling_period_count"],
            "rolling_train_periods": base_metadata["rolling_train_periods"],
            "rolling_val_periods": base_metadata["rolling_val_periods"],
            "rolling_test_periods": base_metadata["rolling_test_periods"],
            "rolling_step": base_metadata["rolling_step"],
            "rolling_num_folds": base_metadata["rolling_num_folds"],
            "fold_index": fold_index,
            "train_count": int(len(split["train_x"])),
            "val_count": int(len(split["val_x"])),
            "test_count": int(len(split["test_x"])),
            "source_summaries": source_summaries,
            "standardize_inputs": config.standardize_inputs,
            "log_volume_inputs": config.log_volume_inputs,
        },
    }


def prepare_experiment_data(config: ExperimentConfig, show_progress: bool = False) -> dict[str, object]:
    """
    Build the event-time dataset used for one training/evaluation run.

    When multiple ticker/day pairs are provided, each pair is split
    chronologically on its own first, then the train/validation/test slices are
    concatenated. That preserves the no-lookahead rule within each dataset.
    """

    if config.split_strategy == "paper_rolling":
        return prepare_paper_rolling_experiment_data(config, show_progress=show_progress)
    if config.split_strategy != "chronological":
        raise ValueError(
            f"Unsupported split_strategy={config.split_strategy!r}. "
            "Use 'chronological' or 'paper_rolling'."
        )

    validate_event_sampling_config(
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
    )
    seed_everything(config.seed)

    sources = resolve_lobster_file_pairs(
        orderbook_path=config.orderbook_path,
        message_path=config.message_path,
        data_dir=config.data_dir,
        tickers=config.tickers,
        n_levels=config.n_levels,
    )

    source_bundles: list[dict[str, Any]] = []
    source_iterator: Sequence[LobsterFilePair] | tqdm = sources
    if show_progress and len(sources) > 1:
        source_iterator = tqdm(sources, desc="Datasets", unit="dataset", leave=False)

    for source in source_iterator:
        source_bundles.append(_prepare_single_source_data(source, config))

    split, feature_columns, source_summaries = _combine_source_splits(source_bundles)
    sampling_totals = _aggregate_sampling_summary(source_summaries)

    if config.standardize_inputs:
        split, mean, std = standardize_features(split)
    else:
        mean = std = None

    metadata = {
        "feature_columns": feature_columns,
        "raw_rows": int(sum(summary["raw_rows"] for summary in source_summaries)),
        "window_count": int(sum(summary["window_count"] for summary in source_summaries)),
        "train_count": int(len(split["train_x"])),
        "val_count": int(len(split["val_x"])),
        "test_count": int(len(split["test_x"])),
        "dataset_count": int(len(source_summaries)),
        "dataset_labels": [summary["dataset_label"] for summary in source_summaries],
        "tickers": sorted({summary["ticker"] for summary in source_summaries}),
        "sampling_mode": _sampling_mode_text(config),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "standardize_inputs": config.standardize_inputs,
        "log_volume_inputs": config.log_volume_inputs,
        "source_summaries": source_summaries,
        **sampling_totals,
    }
    if len(source_summaries) == 1 and "reference_mid" in source_summaries[0]:
        metadata["reference_mid"] = source_summaries[0]["reference_mid"]

    normalization = {
        "standardize_inputs": config.standardize_inputs,
        "mean": mean,
        "std": std,
        "feature_mean_shape": list(mean.shape) if mean is not None else None,
        "feature_std_shape": list(std.shape) if std is not None else None,
    }

    return {
        "split": split,
        "metadata": metadata,
        "normalization": normalization,
    }


def prepare_sequence_data(config: ExperimentConfig, show_progress: bool = False) -> dict[str, object]:
    """
    Build the full sampled rolling-window sequence without splitting it.

    This is useful for additive tuning procedures that want custom chronological
    folds or embargo gaps on top of the standard preprocessing pipeline.
    """

    validate_event_sampling_config(
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
    )
    seed_everything(config.seed)

    sources = resolve_lobster_file_pairs(
        orderbook_path=config.orderbook_path,
        message_path=config.message_path,
        data_dir=config.data_dir,
        tickers=config.tickers,
        n_levels=config.n_levels,
    )

    source_bundles: list[dict[str, Any]] = []
    source_iterator: Sequence[LobsterFilePair] | tqdm = sources
    if show_progress and len(sources) > 1:
        source_iterator = tqdm(sources, desc="Datasets", unit="dataset", leave=False)

    for source in source_iterator:
        source_bundles.append(_prepare_single_source_sequence_data(source, config))

    sequence, feature_columns, source_summaries = _combine_source_sequences(source_bundles)
    sampling_totals = _aggregate_sampling_summary(source_summaries)

    metadata = {
        "feature_columns": feature_columns,
        "raw_rows": int(sum(summary["raw_rows"] for summary in source_summaries)),
        "window_count": int(sum(summary["window_count"] for summary in source_summaries)),
        "dataset_count": int(len(source_summaries)),
        "dataset_labels": [summary["dataset_label"] for summary in source_summaries],
        "tickers": sorted({summary["ticker"] for summary in source_summaries}),
        "sampling_mode": _sampling_mode_text(config),
        "event_sampling_rule": config.event_sampling_rule,
        "price_move_threshold": config.price_move_threshold,
        "price_move_threshold_mode": config.price_move_threshold_mode if config.event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(config.keep_last_sampled_event),
        "standardize_inputs": config.standardize_inputs,
        "log_volume_inputs": config.log_volume_inputs,
        "source_summaries": source_summaries,
        **sampling_totals,
    }

    return {
        "sequence": sequence,
        "metadata": metadata,
        "source_bundles": source_bundles,
    }


def run_training_job(
    config: ExperimentConfig,
    show_progress: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Train one configuration, keep the best validation checkpoint, and evaluate it."""

    overall_start = perf_counter()
    validate_loss_config(config)
    validate_event_sampling_config(
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
    )
    batch_progress = _show_batch_progress(config, show_progress)
    if show_progress:
        sampling_mode = _sampling_mode_text(config)
        _log_message(
            log_fn,
            f"[prep] feature_set={config.feature_set} sampling={sampling_mode} "
            f"loss={config.training_loss}",
            show_progress=show_progress,
        )
        _log_message(log_fn, "[prep] loading data and building windows...", show_progress=show_progress)
    prep_start = perf_counter()
    data_bundle = prepare_experiment_data(config, show_progress=batch_progress)
    prep_seconds = perf_counter() - prep_start
    split = data_bundle["split"]
    device = get_device()
    metadata = data_bundle["metadata"]

    if show_progress:
        ticker_text = ",".join(metadata["tickers"])
        retained_text = ""
        if metadata.get("rows_before_sampling") is not None:
            retained_text = (
                f" sampled_rows={metadata['rows_after_sampling']}/{metadata['rows_before_sampling']}"
                f" ({metadata['retained_fraction']:.1%})"
            )
        _log_message(
            log_fn,
            f"[prep] done in {prep_seconds:.1f}s | "
            f"datasets={metadata['dataset_count']} "
            f"tickers={ticker_text} "
            f"train={metadata['train_count']} "
            f"val={metadata['val_count']} "
            f"test={metadata['test_count']} "
            f"windows={metadata['window_count']} "
            f"{retained_text} "
            f"device={device}",
            show_progress=show_progress,
        )

    model = build_model(config, total_feature_dim=split["train_x"].shape[-1], device=device)
    loss_state = prepare_loss_state(split, config)
    train_start = perf_counter()
    history = train_model(
        model=model,
        split=split,
        config=config,
        device=device,
        show_progress=batch_progress,
        loss_state=loss_state,
        log_fn=log_fn,
    )
    train_seconds = perf_counter() - train_start

    if show_progress:
        _log_message(log_fn, "[eval] validation metrics...", show_progress=show_progress)
    validation_metrics = evaluate_model(
        model,
        split["val_x"],
        split["val_y"],
        config.batch_size,
        device,
        show_progress=batch_progress,
        description="Validation eval",
    )

    if show_progress:
        _log_message(log_fn, "[eval] test metrics...", show_progress=show_progress)
    test_metrics = evaluate_model(
        model,
        split["test_x"],
        split["test_y"],
        config.batch_size,
        device,
        show_progress=batch_progress,
        description="Test eval",
    )
    train_predictions = predict_model(
        model,
        split["train_x"],
        config.batch_size,
        device,
        show_progress=False,
        description="Train predictions",
    )
    val_predictions = predict_model(
        model,
        split["val_x"],
        config.batch_size,
        device,
        show_progress=False,
        description="Validation predictions",
    )
    test_predictions = predict_model(
        model,
        split["test_x"],
        config.batch_size,
        device,
        show_progress=batch_progress,
        description="Test predictions",
    )
    total_seconds = perf_counter() - overall_start

    results = {
        "config": asdict(config),
        "device": str(device),
        "metadata": metadata,
        "history": history,
        "normalization": {
            "standardize_inputs": data_bundle["normalization"]["standardize_inputs"],
            "feature_mean_shape": data_bundle["normalization"]["feature_mean_shape"],
            "feature_std_shape": data_bundle["normalization"]["feature_std_shape"],
        },
        "training_loss": loss_state["summary"],
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "timing": {
            "prep_seconds": prep_seconds,
            "train_seconds": train_seconds,
            "total_seconds": total_seconds,
        },
    }

    if show_progress:
        _log_message(
            log_fn,
            f"[done] feature_set={config.feature_set} "
            f"loss={config.training_loss} "
            f"val_mae={validation_metrics['mae']:.6f} "
            f"test_mae={test_metrics['mae']:.6f} "
            f"total_time={total_seconds / 60.0:.1f} min",
            show_progress=show_progress,
        )

    return {
        "model": model,
        "results": results,
        "split": split,
        "normalization": data_bundle["normalization"],
        "train_predictions": train_predictions,
        "val_predictions": val_predictions,
        "test_predictions": test_predictions,
    }


def _mean_metric_dict(metric_dicts: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([metrics[key] for metrics in metric_dicts]))
        for key in metric_dicts[0]
    }


def _release_memory(device: torch.device | None = None) -> None:
    """Encourage Python / CUDA to release memory between large experiment stages."""

    gc.collect()
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()


def _candidate_cache_dir(output_dir: str | Path, config: ExperimentConfig) -> Path:
    """Build a deterministic cache directory for one exact training configuration."""

    output_dir = Path(output_dir)
    cache_payload = asdict(config)
    cache_key = hashlib.sha1(json.dumps(_json_ready(cache_payload), sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return output_dir / "_runtime" / f"{config.feature_set}_h{config.horizon}_{cache_key}"


def _save_rolling_fold_artifact(
    artifact_path: str | Path,
    model: SiameseCNNLSTM,
    config: ExperimentConfig,
    fold_summary: dict[str, object],
    normalization: dict[str, object],
    split: dict[str, np.ndarray],
    test_predictions: np.ndarray,
) -> Path:
    """Persist one completed rolling fold so future reruns can resume from it."""

    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict_cpu = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    artifact = {
        "artifact_type": "siamese_lobster_rolling_fold",
        "config": asdict(config),
        "fold_summary": fold_summary,
        "model_state_dict": state_dict_cpu,
        "model_hyperparameters": model.hyperparameter_summary(),
        "normalization_mean": normalization["mean"],
        "normalization_std": normalization["std"],
        "test_predictions": test_predictions.astype(np.float32),
    }
    artifact.update(_split_artifact_payload(split, "train"))
    artifact.update(_split_artifact_payload(split, "val"))
    artifact.update(_split_artifact_payload(split, "test"))
    torch.save(artifact, artifact_path)
    return artifact_path


def _restore_model_from_fold_artifact(
    artifact: dict[str, Any],
    device: torch.device | None = None,
) -> SiameseCNNLSTM:
    """Recreate a fold model from a saved rolling-fold artifact."""

    config = ExperimentConfig(**artifact["config"])
    feature_columns = artifact["fold_summary"]["metadata"]["feature_columns"]
    model = build_model(config, total_feature_dim=len(feature_columns), device=device)
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    return model


def _write_rolling_progress(
    progress_path: str | Path,
    config: ExperimentConfig,
    completed_folds: list[dict[str, object]],
    fold_count: int,
) -> None:
    """Update a lightweight JSON progress file after each completed fold."""

    progress_path = Path(progress_path)
    progress_payload = {
        "artifact_type": "siamese_lobster_rolling_progress",
        "config": _json_ready(asdict(config)),
        "completed_fold_count": len(completed_folds),
        "fold_count": fold_count,
        "completed_folds": [
            {
                "fold_index": int(fold["fold_index"]),
                "validation_metrics": fold["validation_metrics"],
                "test_metrics": fold["test_metrics"],
                "cache_path": str(fold["cache_path"]),
            }
            for fold in completed_folds
        ],
    }
    progress_path.write_text(json.dumps(_json_ready(progress_payload), indent=2), encoding="utf-8")


def run_paper_rolling_training_job(
    config: ExperimentConfig,
    show_progress: bool = True,
    runtime_dir: str | Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Train/evaluate each paper-style rolling fold and aggregate the out-of-sample results."""

    overall_start = perf_counter()
    validate_loss_config(config)
    validate_event_sampling_config(
        event_sampling_rule=config.event_sampling_rule,
        price_move_threshold=config.price_move_threshold,
        price_move_threshold_mode=config.price_move_threshold_mode,
    )
    batch_progress = _show_batch_progress(config, show_progress)
    runtime_path = Path(runtime_dir) if runtime_dir is not None else None
    if runtime_path is not None:
        runtime_path.mkdir(parents=True, exist_ok=True)
    progress_path = runtime_path / "rolling_progress.json" if runtime_path is not None else None

    if show_progress:
        sampling_mode = _sampling_mode_text(config)
        _log_message(
            log_fn,
            f"[prep] feature_set={config.feature_set} sampling={sampling_mode} "
            f"split_strategy=paper_rolling loss={config.training_loss}",
            show_progress=show_progress,
        )
        _log_message(log_fn, "[prep] loading data and building rolling folds...", show_progress=show_progress)

    prep_start = perf_counter()
    prepared_bundle = prepare_paper_rolling_experiment_data(config, show_progress=batch_progress)
    prep_seconds = perf_counter() - prep_start
    fold_count = int(prepared_bundle["fold_count"])
    base_metadata = prepared_bundle["metadata"]
    device = get_device()

    if show_progress:
        ticker_text = ",".join(base_metadata["tickers"])
        retained_text = ""
        if base_metadata.get("rows_before_sampling") is not None:
            retained_text = (
                f" sampled_rows={base_metadata['rows_after_sampling']}/{base_metadata['rows_before_sampling']}"
                f" ({base_metadata['retained_fraction']:.1%})"
            )
        _log_message(
            log_fn,
            f"[prep] done in {prep_seconds:.1f}s | "
            f"datasets={base_metadata['dataset_count']} "
            f"tickers={ticker_text} "
            f"folds={fold_count} "
            f"windows={base_metadata['window_count']} "
            f"{retained_text} "
            f"device={device}",
            show_progress=show_progress,
        )

    fold_results: list[dict[str, object]] = []
    test_prediction_parts: list[np.ndarray] = []
    test_target_parts: list[np.ndarray] = []
    test_timestamp_parts: list[np.ndarray] = []
    test_dataset_parts: list[np.ndarray] = []
    best_fold_summary: dict[str, object] | None = None
    best_fold_artifact_path: Path | None = None
    best_fold_model_in_memory: SiameseCNNLSTM | None = None
    best_fold_normalization_in_memory: dict[str, object] | None = None
    best_fold_split_in_memory: dict[str, np.ndarray] | None = None

    train_seconds_total = 0.0
    completed_fold_records: list[dict[str, object]] = []
    fold_indices = list(range(fold_count))
    fold_iterator = tqdm(fold_indices, desc="Rolling folds", unit="fold") if batch_progress else fold_indices
    for fold_index in fold_iterator:
        fold_cache_path = runtime_path / f"fold_{fold_index:02d}.pt" if runtime_path is not None else None
        cached_artifact: dict[str, Any] | None = None
        if fold_cache_path is not None and fold_cache_path.exists():
            cached_artifact = load_training_artifact(fold_cache_path, map_location="cpu")
            if show_progress:
                _log_message(
                    log_fn,
                    f"--- Rolling fold {fold_index + 1}/{fold_count} loaded from cache ---",
                    show_progress=show_progress,
                )

        if cached_artifact is not None:
            fold_summary = cached_artifact["fold_summary"]
            fold_summary.setdefault(
                "training_loss",
                {
                    "name": config.training_loss,
                    "weighting_scope": config.loss_weighting_scope,
                    "note": "Loaded from an older fold artifact without an explicit loss summary.",
                },
            )
            fold_results.append(fold_summary)
            train_seconds_total += float(fold_summary["timing"]["train_seconds"])
            test_prediction_parts.append(np.asarray(cached_artifact["test_predictions"], dtype=np.float32))
            test_target_parts.append(np.asarray(cached_artifact["test_targets"], dtype=np.float32))
            test_timestamp_parts.append(pd.to_datetime(cached_artifact["test_timestamps"]).to_numpy())
            test_dataset_parts.append(np.asarray(cached_artifact["test_dataset_ids"], dtype=object))

            completed_fold_records.append(
                {
                    "fold_index": fold_index,
                    "validation_metrics": fold_summary["validation_metrics"],
                    "test_metrics": fold_summary["test_metrics"],
                    "cache_path": fold_cache_path,
                }
            )

            if best_fold_summary is None or fold_summary["validation_metrics"]["mae"] < best_fold_summary["validation_metrics"]["mae"]:
                best_fold_summary = fold_summary
                best_fold_artifact_path = fold_cache_path

            if show_progress:
                if batch_progress:
                    fold_iterator.set_postfix(
                        fold=fold_index + 1,
                        val_mae=f"{fold_summary['validation_metrics']['mae']:.6f}",
                        test_mae=f"{fold_summary['test_metrics']['mae']:.6f}",
                    )
                else:
                    _log_message(
                        log_fn,
                        f"[fold {fold_index + 1}/{fold_count}] cache val_mae={fold_summary['validation_metrics']['mae']:.6f} "
                        f"test_mae={fold_summary['test_metrics']['mae']:.6f}",
                        show_progress=show_progress,
                    )
            continue

        fold_bundle = materialize_paper_rolling_fold(prepared_bundle, config=config, fold_index=fold_index)
        split = fold_bundle["split"]
        fold_metadata = fold_bundle["metadata"]
        normalization = fold_bundle["normalization"]

        if show_progress:
            _log_message(
                log_fn,
                f"--- Rolling fold {fold_index + 1}/{fold_count} "
                f"(val/train/test periods follow the paper-style order) ---",
                show_progress=show_progress,
            )

        model = build_model(config, total_feature_dim=split["train_x"].shape[-1], device=device)
        loss_state = prepare_loss_state(split, config)
        train_start = perf_counter()
        history = train_model(
            model=model,
            split=split,
            config=config,
            device=device,
            show_progress=batch_progress,
            loss_state=loss_state,
            log_fn=log_fn,
        )
        train_seconds = perf_counter() - train_start
        train_seconds_total += train_seconds

        validation_metrics = evaluate_model(
            model,
            split["val_x"],
            split["val_y"],
            config.batch_size,
            device,
            show_progress=batch_progress,
            description=f"Fold {fold_index + 1} validation",
        )
        test_metrics = evaluate_model(
            model,
            split["test_x"],
            split["test_y"],
            config.batch_size,
            device,
            show_progress=batch_progress,
            description=f"Fold {fold_index + 1} test",
        )
        test_predictions = predict_model(
            model,
            split["test_x"],
            config.batch_size,
            device,
            show_progress=batch_progress,
            description=f"Fold {fold_index + 1} predictions",
        )

        fold_summary = {
            "fold_index": fold_index,
            "history": history,
            "training_loss": loss_state["summary"],
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "metadata": fold_metadata,
            "timing": {"train_seconds": train_seconds},
        }
        fold_results.append(fold_summary)
        test_prediction_parts.append(test_predictions)
        test_target_parts.append(split["test_y"])
        test_timestamp_parts.append(split["test_ts"])
        test_dataset_parts.append(split["test_dataset"])

        if fold_cache_path is not None:
            _save_rolling_fold_artifact(
                artifact_path=fold_cache_path,
                model=model,
                config=config,
                fold_summary=fold_summary,
                normalization=normalization,
                split=split,
                test_predictions=test_predictions,
            )
            completed_fold_records.append(
                {
                    "fold_index": fold_index,
                    "validation_metrics": validation_metrics,
                    "test_metrics": test_metrics,
                    "cache_path": fold_cache_path,
                }
            )
            if progress_path is not None:
                _write_rolling_progress(progress_path, config=config, completed_folds=completed_fold_records, fold_count=fold_count)

        if best_fold_summary is None or validation_metrics["mae"] < best_fold_summary["validation_metrics"]["mae"]:
            best_fold_summary = fold_summary
            best_fold_artifact_path = fold_cache_path
            if runtime_path is None:
                best_fold_model_in_memory = model
                best_fold_normalization_in_memory = normalization
                best_fold_split_in_memory = split

        if show_progress:
            if batch_progress:
                fold_iterator.set_postfix(
                    fold=fold_index + 1,
                    val_mae=f"{validation_metrics['mae']:.6f}",
                    test_mae=f"{test_metrics['mae']:.6f}",
                )
            else:
                _log_message(
                    log_fn,
                    f"[fold {fold_index + 1}/{fold_count}] val_mae={validation_metrics['mae']:.6f} "
                    f"test_mae={test_metrics['mae']:.6f}",
                    show_progress=show_progress,
                )

        if runtime_path is not None or best_fold_model_in_memory is not model:
            del model
        if runtime_path is not None or best_fold_split_in_memory is not split:
            del split
        if runtime_path is not None or best_fold_normalization_in_memory is not normalization:
            del normalization
        del fold_bundle, fold_metadata, history, validation_metrics, test_metrics, test_predictions, loss_state
        _release_memory(device)

    if best_fold_summary is None:
        raise RuntimeError("Rolling training did not produce any fold checkpoints.")

    aggregate_validation_metrics = _mean_metric_dict([fold["validation_metrics"] for fold in fold_results])
    aggregate_test_metrics = _mean_metric_dict([fold["test_metrics"] for fold in fold_results])
    total_seconds = perf_counter() - overall_start

    aggregated_test_predictions = np.concatenate(test_prediction_parts, axis=0)
    aggregated_test_targets = np.concatenate(test_target_parts, axis=0)
    aggregated_test_timestamps = np.concatenate(test_timestamp_parts, axis=0)
    aggregated_test_datasets = np.concatenate(test_dataset_parts, axis=0)

    if best_fold_artifact_path is not None and best_fold_artifact_path.exists():
        best_fold_artifact = load_training_artifact(best_fold_artifact_path, map_location="cpu")
        best_fold_model = _restore_model_from_fold_artifact(best_fold_artifact, device=device)
        best_fold_normalization = {
            "standardize_inputs": config.standardize_inputs,
            "mean": best_fold_artifact["normalization_mean"],
            "std": best_fold_artifact["normalization_std"],
            "feature_mean_shape": list(best_fold_artifact["normalization_mean"].shape)
            if best_fold_artifact["normalization_mean"] is not None
            else None,
            "feature_std_shape": list(best_fold_artifact["normalization_std"].shape)
            if best_fold_artifact["normalization_std"] is not None
            else None,
        }
        best_fold_split = {
            "train_y": np.asarray(best_fold_artifact["train_targets"], dtype=np.float32)
            if best_fold_artifact.get("train_targets") is not None
            else None,
            "train_ts": pd.to_datetime(best_fold_artifact["train_timestamps"]).to_numpy()
            if best_fold_artifact.get("train_timestamps") is not None
            else None,
            "train_dataset": np.asarray(best_fold_artifact["train_dataset_ids"], dtype=object)
            if best_fold_artifact.get("train_dataset_ids") is not None
            else None,
            "val_y": np.asarray(best_fold_artifact["val_targets"], dtype=np.float32)
            if best_fold_artifact.get("val_targets") is not None
            else None,
            "val_ts": pd.to_datetime(best_fold_artifact["val_timestamps"]).to_numpy()
            if best_fold_artifact.get("val_timestamps") is not None
            else None,
            "val_dataset": np.asarray(best_fold_artifact["val_dataset_ids"], dtype=object)
            if best_fold_artifact.get("val_dataset_ids") is not None
            else None,
            "test_y": np.asarray(best_fold_artifact["test_targets"], dtype=np.float32),
            "test_ts": pd.to_datetime(best_fold_artifact["test_timestamps"]).to_numpy(),
            "test_dataset": np.asarray(best_fold_artifact["test_dataset_ids"], dtype=object),
        }
    else:
        best_fold_model = best_fold_model_in_memory
        best_fold_normalization = best_fold_normalization_in_memory
        best_fold_split = best_fold_split_in_memory

    if best_fold_model is None or best_fold_normalization is None or best_fold_split is None:
        raise RuntimeError("Unable to restore the best rolling fold checkpoint.")

    best_fold_eval_bundle = materialize_paper_rolling_fold(
        prepared_bundle,
        config=config,
        fold_index=int(best_fold_summary["fold_index"]),
    )
    best_fold_eval_split = best_fold_eval_bundle["split"]
    train_predictions = predict_model(
        best_fold_model,
        best_fold_eval_split["train_x"],
        config.batch_size,
        device,
        show_progress=False,
        description="Best-fold train predictions",
    )
    val_predictions = predict_model(
        best_fold_model,
        best_fold_eval_split["val_x"],
        config.batch_size,
        device,
        show_progress=False,
        description="Best-fold validation predictions",
    )

    results = {
        "config": asdict(config),
        "device": str(device),
        "metadata": {
            **base_metadata,
            "train_count": int(np.mean([fold["metadata"]["train_count"] for fold in fold_results])),
            "val_count": int(np.mean([fold["metadata"]["val_count"] for fold in fold_results])),
            "test_count": int(np.mean([fold["metadata"]["test_count"] for fold in fold_results])),
            "folds": fold_results,
            "best_fold_index": int(best_fold_summary["fold_index"]),
        },
        "history": fold_results,
        "normalization": {
            "standardize_inputs": config.standardize_inputs,
            "feature_mean_shape": best_fold_normalization["feature_mean_shape"],
            "feature_std_shape": best_fold_normalization["feature_std_shape"],
        },
        "training_loss": {
            "name": config.training_loss,
            "weighting_scope": config.loss_weighting_scope,
            "fold_summaries": [fold.get("training_loss") for fold in fold_results],
        },
        "validation_metrics": aggregate_validation_metrics,
        "test_metrics": aggregate_test_metrics,
        "timing": {
            "prep_seconds": prep_seconds,
            "train_seconds": train_seconds_total,
            "total_seconds": total_seconds,
        },
    }

    if show_progress:
        _log_message(
            log_fn,
            f"[done] feature_set={config.feature_set} "
            f"loss={config.training_loss} "
            f"avg_val_mae={aggregate_validation_metrics['mae']:.6f} "
            f"avg_test_mae={aggregate_test_metrics['mae']:.6f} "
            f"best_fold={best_fold_summary['fold_index']} "
            f"total_time={total_seconds / 60.0:.1f} min",
            show_progress=show_progress,
        )

    return {
        "model": best_fold_model,
        "results": results,
        "split": {
            **best_fold_eval_split,
            "test_y": aggregated_test_targets.astype(np.float32),
            "test_ts": aggregated_test_timestamps,
            "test_dataset": aggregated_test_datasets,
        },
        "normalization": best_fold_normalization,
        "train_predictions": train_predictions.astype(np.float32),
        "val_predictions": val_predictions.astype(np.float32),
        "test_predictions": aggregated_test_predictions.astype(np.float32),
    }


def run_candidate_training_job(
    config: ExperimentConfig,
    show_progress: bool = True,
    runtime_dir: str | Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Dispatch between a simple chronological split and the paper-style rolling procedure."""

    if config.split_strategy == "paper_rolling":
        return run_paper_rolling_training_job(
            config,
            show_progress=show_progress,
            runtime_dir=runtime_dir,
            log_fn=log_fn,
        )
    return run_training_job(config, show_progress=show_progress, log_fn=log_fn)


def run_experiment(config: ExperimentConfig) -> dict[str, object]:
    """Backward-compatible helper returning the serializable results only."""

    return run_candidate_training_job(config)["results"]


def _timestamps_to_strings(timestamps: np.ndarray) -> list[str]:
    return timestamps.astype("datetime64[ns]").astype(str).tolist()


def _split_artifact_payload(split: dict[str, np.ndarray], split_name: str) -> dict[str, object]:
    """Serialize one split slice into optional artifact fields."""

    y = split.get(f"{split_name}_y")
    timestamps = split.get(f"{split_name}_ts")
    dataset_ids = split.get(f"{split_name}_dataset")

    return {
        f"{split_name}_targets": np.asarray(y, dtype=np.float32) if y is not None else None,
        f"{split_name}_timestamps": _timestamps_to_strings(np.asarray(timestamps)) if timestamps is not None else None,
        f"{split_name}_dataset_ids": np.asarray(dataset_ids, dtype=object).tolist() if dataset_ids is not None else None,
    }


def save_training_artifact(
    output_path: str | Path,
    training_job: dict[str, object],
) -> Path:
    """
    Save a trained model plus the metadata needed to reload and test it later.

    The artifact is a single PyTorch `.pt` file so the notebook can load it
    without juggling separate config, weights, and metrics files.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    split = training_job["split"]
    normalization = training_job["normalization"]
    model = training_job["model"]
    state_dict_cpu = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    artifact = {
        "artifact_type": "siamese_lobster_checkpoint",
        "results": training_job["results"],
        "model_state_dict": state_dict_cpu,
        "model_hyperparameters": model.hyperparameter_summary(),
        "normalization_mean": normalization["mean"],
        "normalization_std": normalization["std"],
    }
    artifact.update(_split_artifact_payload(split, "train"))
    artifact.update(_split_artifact_payload(split, "val"))
    artifact.update(_split_artifact_payload(split, "test"))
    for split_name in ("train", "val", "test"):
        prediction_key = f"{split_name}_predictions"
        if prediction_key in training_job:
            artifact[prediction_key] = np.asarray(training_job[prediction_key], dtype=np.float32)
    torch.save(artifact, output_path)
    return output_path


def load_training_artifact(
    artifact_path: str | Path,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load a saved `.pt` artifact produced by `save_training_artifact`."""

    load_kwargs: dict[str, Any] = {"map_location": map_location or "cpu"}
    try:
        return torch.load(artifact_path, weights_only=False, **load_kwargs)
    except TypeError:
        return torch.load(artifact_path, **load_kwargs)


def restore_model_from_artifact(
    artifact: dict[str, Any],
    device: torch.device | None = None,
) -> tuple[ExperimentConfig, SiameseCNNLSTM]:
    """Recreate the model object and load the saved parameters."""

    config = ExperimentConfig(**artifact["results"]["config"])
    feature_columns = artifact["results"]["metadata"]["feature_columns"]
    model = build_model(config, total_feature_dim=len(feature_columns), device=device)
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    return config, model


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _create_run_logger(output_dir: str | Path, log_name: str = "run.log", echo: bool = True) -> RunLogger:
    """Create a timestamped file logger inside one experiment directory."""

    return RunLogger(Path(output_dir) / log_name, echo=echo)


def _summarize_training_job(
    feature_set: str,
    training_job: dict[str, object],
    elapsed_seconds: float,
    checkpoint_path: str | Path | None = None,
    trial_index: int | None = None,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "feature_set": feature_set,
        "validation_metrics": training_job["results"]["validation_metrics"],
        "test_metrics": training_job["results"]["test_metrics"],
        "metadata": {
            "sampling_mode": training_job["results"]["metadata"]["sampling_mode"],
            "event_sampling_rule": training_job["results"]["metadata"].get("event_sampling_rule", "all_ticks"),
            "price_move_threshold": training_job["results"]["metadata"].get("price_move_threshold"),
            "price_move_threshold_mode": training_job["results"]["metadata"].get("price_move_threshold_mode"),
            "rows_before_sampling": training_job["results"]["metadata"].get("rows_before_sampling"),
            "rows_after_sampling": training_job["results"]["metadata"].get("rows_after_sampling"),
            "retained_fraction": training_job["results"]["metadata"].get("retained_fraction"),
            "split_strategy": training_job["results"]["metadata"].get("split_strategy", "chronological"),
            "dataset_count": training_job["results"]["metadata"]["dataset_count"],
            "tickers": training_job["results"]["metadata"]["tickers"],
            "train_count": training_job["results"]["metadata"]["train_count"],
            "val_count": training_job["results"]["metadata"]["val_count"],
            "test_count": training_job["results"]["metadata"]["test_count"],
        },
        "timing": {
            "total_seconds": elapsed_seconds,
            "total_minutes": elapsed_seconds / 60.0,
        },
        "horizon": training_job["results"]["config"]["horizon"],
        "hyperparameters": {
            "learning_rate": training_job["results"]["config"]["learning_rate"],
            "weight_decay": training_job["results"]["config"]["weight_decay"],
            "batch_size": training_job["results"]["config"]["batch_size"],
            "hidden_dim": training_job["results"]["config"]["hidden_dim"],
            "inception_channels": training_job["results"]["config"]["inception_channels"],
            "dropout": training_job["results"]["config"]["dropout"],
            "standardize_inputs": training_job["results"]["config"]["standardize_inputs"],
            "log_volume_inputs": training_job["results"]["config"]["log_volume_inputs"],
        },
        "training_loss": {
            "name": training_job["results"]["config"]["training_loss"],
            "weighting_scope": training_job["results"]["config"]["loss_weighting_scope"],
        },
    }
    if checkpoint_path is not None:
        summary["checkpoint_path"] = str(checkpoint_path)
    if trial_index is not None:
        summary["trial_index"] = trial_index
    return summary


def train_feature_search(
    base_config: ExperimentConfig,
    feature_sets: Sequence[str],
    output_dir: str | Path,
) -> dict[str, object]:
    """
    Train one candidate per feature set and save the best validation model.

    This is the main "best model" entrypoint for the project: by default it
    compares the paper-faithful raw-LOB path against the OFI path and keeps the
    checkpoint with the lowest validation MAE.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _create_run_logger(output_dir)

    candidate_summaries: list[dict[str, object]] = []
    best_job: dict[str, object] | None = None
    best_summary: dict[str, object] | None = None

    feature_bar = tqdm(feature_sets, desc="Feature runs", unit="model") if base_config.progress_mode == "batch" else None
    feature_iterator = feature_bar if feature_bar is not None else feature_sets
    for feature_set in feature_iterator:
        candidate_config = replace(base_config, feature_set=feature_set)
        candidate_runtime_dir = _candidate_cache_dir(output_dir, candidate_config)
        logger.log(f"=== Training feature_set={feature_set} ===")
        candidate_start = perf_counter()
        training_job = run_candidate_training_job(
            candidate_config,
            show_progress=True,
            runtime_dir=candidate_runtime_dir,
            log_fn=logger.log,
        )
        candidate_seconds = perf_counter() - candidate_start

        candidate_path = save_training_artifact(output_dir / f"{feature_set}_model.pt", training_job)
        summary = _summarize_training_job(
            feature_set=feature_set,
            training_job=training_job,
            elapsed_seconds=candidate_seconds,
            checkpoint_path=candidate_path,
        )
        candidate_summaries.append(summary)
        if feature_bar is not None:
            feature_bar.set_postfix(
                feature_set=feature_set,
                val_mae=f"{summary['validation_metrics']['mae']:.6f}",
                minutes=f"{candidate_seconds / 60.0:.1f}",
            )

        if best_summary is None or summary["validation_metrics"]["mae"] < best_summary["validation_metrics"]["mae"]:
            best_job = training_job
            best_summary = summary
        else:
            del training_job
            _release_memory()

    if best_job is None or best_summary is None:
        raise RuntimeError("No training jobs were executed.")

    best_checkpoint = save_training_artifact(output_dir / "best_model.pt", best_job)
    search_summary = {
        "search_type": "feature_search",
        "best_feature_set": best_summary["feature_set"],
        "best_checkpoint_path": str(best_checkpoint),
        "best_validation_metrics": best_summary["validation_metrics"],
        "best_test_metrics": best_summary["test_metrics"],
        "candidates": candidate_summaries,
    }

    summary_path = output_dir / "model_search_summary.json"
    summary_path.write_text(json.dumps(_json_ready(search_summary), indent=2), encoding="utf-8")
    logger.log(f"Saved best checkpoint to {best_checkpoint}")
    logger.log(f"Saved search summary to {summary_path}")
    return search_summary


def run_hyperparameter_grid_search(
    base_config: ExperimentConfig,
    feature_sets: Sequence[str],
    output_dir: str | Path,
    learning_rates: Sequence[float],
    weight_decays: Sequence[float],
    batch_sizes: Sequence[int],
) -> dict[str, object]:
    """Run the paper-style grid over learning rate, weight decay, and batch size."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _create_run_logger(output_dir)

    grid_points = list(itertools.product(feature_sets, learning_rates, weight_decays, batch_sizes))
    if not grid_points:
        raise ValueError("The hyperparameter grid is empty.")

    trial_summaries: list[dict[str, object]] = []
    best_overall_job: dict[str, object] | None = None
    best_overall_summary: dict[str, object] | None = None
    best_jobs_by_feature: dict[str, dict[str, object]] = {}
    best_summaries_by_feature: dict[str, dict[str, object]] = {}

    grid_bar = tqdm(grid_points, desc="Grid search", unit="trial") if base_config.progress_mode == "batch" else None
    grid_iterator = grid_bar if grid_bar is not None else grid_points
    for trial_index, (feature_set, learning_rate, weight_decay, batch_size) in enumerate(grid_iterator, start=1):
        candidate_config = replace(
            base_config,
            feature_set=feature_set,
            learning_rate=float(learning_rate),
            weight_decay=float(weight_decay),
            batch_size=int(batch_size),
        )
        candidate_runtime_dir = _candidate_cache_dir(output_dir, candidate_config)
        logger.log(
            f"\n=== Grid trial {trial_index}/{len(grid_points)} "
            f"feature_set={feature_set} lr={learning_rate} wd={weight_decay} batch={batch_size} ==="
        )
        trial_start = perf_counter()
        training_job = run_candidate_training_job(
            candidate_config,
            show_progress=True,
            runtime_dir=candidate_runtime_dir,
            log_fn=logger.log,
        )
        trial_seconds = perf_counter() - trial_start

        summary = _summarize_training_job(
            feature_set=feature_set,
            training_job=training_job,
            elapsed_seconds=trial_seconds,
            trial_index=trial_index,
        )
        trial_summaries.append(summary)
        if grid_bar is not None:
            grid_bar.set_postfix(
                trial=trial_index,
                feature_set=feature_set,
                val_mae=f"{summary['validation_metrics']['mae']:.6f}",
            )

        best_feature_summary = best_summaries_by_feature.get(feature_set)
        if best_feature_summary is None or summary["validation_metrics"]["mae"] < best_feature_summary["validation_metrics"]["mae"]:
            best_jobs_by_feature[feature_set] = training_job
            best_summaries_by_feature[feature_set] = summary

        if best_overall_summary is None or summary["validation_metrics"]["mae"] < best_overall_summary["validation_metrics"]["mae"]:
            best_overall_job = training_job
            best_overall_summary = summary
        elif best_jobs_by_feature.get(feature_set) is not training_job:
            del training_job
            _release_memory()

    if best_overall_job is None or best_overall_summary is None:
        raise RuntimeError("No grid-search trials were executed.")

    best_by_feature_set: dict[str, dict[str, object]] = {}
    for feature_set, training_job in best_jobs_by_feature.items():
        feature_checkpoint = save_training_artifact(output_dir / f"{feature_set}_model.pt", training_job)
        feature_summary = dict(best_summaries_by_feature[feature_set])
        feature_summary["checkpoint_path"] = str(feature_checkpoint)
        best_by_feature_set[feature_set] = feature_summary

    best_checkpoint = save_training_artifact(output_dir / "best_model.pt", best_overall_job)
    search_summary = {
        "search_type": "grid_search",
        "grid": {
            "learning_rates": list(learning_rates),
            "weight_decays": list(weight_decays),
            "batch_sizes": list(batch_sizes),
        },
        "best_feature_set": best_overall_summary["feature_set"],
        "best_checkpoint_path": str(best_checkpoint),
        "best_validation_metrics": best_overall_summary["validation_metrics"],
        "best_test_metrics": best_overall_summary["test_metrics"],
        "best_hyperparameters": best_overall_summary["hyperparameters"],
        "best_by_feature_set": best_by_feature_set,
        "trials": trial_summaries,
    }

    summary_path = output_dir / "grid_search_summary.json"
    summary_path.write_text(json.dumps(_json_ready(search_summary), indent=2), encoding="utf-8")
    logger.log(f"Saved best checkpoint to {best_checkpoint}")
    logger.log(f"Saved grid summary to {summary_path}")
    return search_summary


def run_horizon_sweep(
    base_config: ExperimentConfig,
    feature_sets: Sequence[str],
    output_dir: str | Path,
    horizons: Sequence[int],
    grid_search: bool = False,
    learning_rates: Sequence[float] | None = None,
    weight_decays: Sequence[float] | None = None,
    batch_sizes: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run one feature search or grid search for each requested forecasting horizon."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _create_run_logger(output_dir)

    horizon_summaries: list[dict[str, object]] = []
    horizon_bar = tqdm(horizons, desc="Horizons", unit="h") if base_config.progress_mode == "batch" else None
    horizon_iterator = horizon_bar if horizon_bar is not None else horizons

    for horizon in horizon_iterator:
        horizon_config = replace(base_config, horizon=int(horizon))
        horizon_dir = output_dir / f"h{horizon}"
        logger.log(f"##### Running horizon h={horizon} #####")

        if grid_search:
            if learning_rates is None or weight_decays is None or batch_sizes is None:
                raise ValueError("Grid-search horizon sweep requires explicit learning_rates, weight_decays, and batch_sizes.")
            summary = run_hyperparameter_grid_search(
                base_config=horizon_config,
                feature_sets=feature_sets,
                output_dir=horizon_dir,
                learning_rates=learning_rates,
                weight_decays=weight_decays,
                batch_sizes=batch_sizes,
            )
        else:
            summary = train_feature_search(
                base_config=horizon_config,
                feature_sets=feature_sets,
                output_dir=horizon_dir,
            )

        horizon_summary = {"horizon": int(horizon), "output_dir": str(horizon_dir), **summary}
        horizon_summaries.append(horizon_summary)
        best_mae = horizon_summary["best_validation_metrics"]["mae"]
        if horizon_bar is not None:
            horizon_bar.set_postfix(h=int(horizon), best_val_mae=f"{best_mae:.6f}")
        _release_memory()

    best_summary = min(horizon_summaries, key=lambda item: item["best_validation_metrics"]["mae"])
    sweep_summary = {
        "search_type": "horizon_grid_search" if grid_search else "horizon_feature_search",
        "horizons": [int(horizon) for horizon in horizons],
        "best_horizon": int(best_summary["horizon"]),
        "best_checkpoint_path": best_summary["best_checkpoint_path"],
        "best_validation_metrics": best_summary["best_validation_metrics"],
        "best_test_metrics": best_summary["best_test_metrics"],
        "runs": horizon_summaries,
    }

    summary_name = "horizon_grid_search_summary.json" if grid_search else "horizon_feature_search_summary.json"
    summary_path = output_dir / summary_name
    summary_path.write_text(json.dumps(_json_ready(sweep_summary), indent=2), encoding="utf-8")
    logger.log(f"Saved horizon sweep summary to {summary_path}")
    return sweep_summary


def _parse_feature_sets(value: str) -> list[str]:
    feature_sets = [item.strip() for item in value.split(",") if item.strip()]
    allowed = {"lob", "ofi"}
    invalid = [item for item in feature_sets if item not in allowed]
    if invalid:
        raise ValueError(f"Unsupported feature sets: {invalid}. Allowed values are {sorted(allowed)}.")
    if not feature_sets:
        raise ValueError("At least one feature set must be provided.")
    return feature_sets


def _parse_optional_int(value: str) -> int | None:
    if value.lower() in {"none", "all"}:
        return None
    return int(value)


def _parse_optional_resample(value: str) -> str | None:
    if value.lower() in {"none", "event"}:
        return None
    return value


def _parse_optional_tickers(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    tickers = tuple(item.strip().upper() for item in value.split(",") if item.strip())
    return tickers or None


def _parse_float_grid(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("Grid values cannot be empty.")
    return values


def _parse_float_tuple(value: str, expected_length: int) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if len(values) != expected_length:
        raise ValueError(f"Expected exactly {expected_length} comma-separated values, got {len(values)}.")
    return values


def _parse_int_grid(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("Grid values cannot be empty.")
    return values


def _parse_horizons(value: str | None) -> list[int] | None:
    if value is None:
        return None
    horizons = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not horizons:
        raise ValueError("At least one horizon must be provided.")
    return horizons


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and save the best Siamese LOBSTER model.")
    parser.add_argument("--orderbook-path", help="Path to one LOBSTER orderbook CSV.")
    parser.add_argument("--message-path", help="Path to the matching LOBSTER message CSV.")
    parser.add_argument("--data-dir", help="Directory containing multiple LOBSTER orderbook/message CSV pairs.")
    parser.add_argument(
        "--tickers",
        help="Optional comma-separated tickers to include from --data-dir. Default: use every matching ticker.",
    )
    parser.add_argument(
        "--output-dir",
        default="models/scratch",
        help="Directory for saved checkpoints and summaries. Default: models/scratch",
    )
    parser.add_argument(
        "--feature-sets",
        default="lob,ofi",
        help="Comma-separated feature sets to compare. Default: lob,ofi",
    )
    parser.add_argument(
        "--resample-freq",
        default="event",
        help="Use 'event' for the paper-faithful tick path or pass a pandas frequency such as '1s'.",
    )
    parser.add_argument(
        "--event-sampling-rule",
        default="all_ticks",
        help="Optional additive event filter. Use 'all_ticks' for the current pipeline or 'price_move' for intrinsic price-move events.",
    )
    parser.add_argument(
        "--price-move-threshold",
        type=float,
        help="Threshold used by --event-sampling-rule price_move. Units depend on --price-move-threshold-mode.",
    )
    parser.add_argument(
        "--price-move-threshold-mode",
        default="absolute",
        help="Interpret --price-move-threshold as absolute dollars, spread multiples, or mid-price basis points. Allowed: absolute, spread_multiple, mid_bps.",
    )
    parser.add_argument(
        "--keep-last-sampled-event",
        action="store_true",
        help="When using --event-sampling-rule price_move, also keep the final event even if the threshold was not hit.",
    )
    parser.add_argument("--n-levels", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument(
        "--horizons",
        help="Optional comma-separated horizons to run like the paper, e.g. 10,20,50.",
    )
    parser.add_argument("--target-clip", type=float, default=1.0)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--split-strategy",
        default="chronological",
        help="Use 'chronological' for one split or 'paper_rolling' for the paper-style rolling procedure.",
    )
    parser.add_argument(
        "--rolling-period-count",
        type=int,
        help="Number of chronological periods for the paper-style rolling split. Default adapts to the requested fold count.",
    )
    parser.add_argument("--rolling-train-periods", type=int, default=5)
    parser.add_argument("--rolling-val-periods", type=int, default=1)
    parser.add_argument("--rolling-test-periods", type=int, default=1)
    parser.add_argument("--rolling-step", type=int, default=1)
    parser.add_argument("--rolling-num-folds", type=int, default=10)
    parser.add_argument(
        "--progress-mode",
        default="epoch",
        help="Console progress style. Use 'epoch' for concise logs or 'batch' for tqdm batch bars.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument(
        "--training-loss",
        default="mae",
        help="Training objective: mae, weighted_mae, weighted_huber, or piecewise_weighted_mae.",
    )
    parser.add_argument(
        "--loss-weighting-scope",
        default="ticker",
        help="Compute weighting statistics per ticker or globally. Allowed: ticker, global.",
    )
    parser.add_argument("--loss-weight-alpha", type=float, default=1.0)
    parser.add_argument("--loss-weight-max", type=float, default=4.0)
    parser.add_argument("--loss-weight-scale-quantile", type=float, default=0.75)
    parser.add_argument("--huber-delta-quantile", type=float, default=0.75)
    parser.add_argument(
        "--piecewise-weight-quantiles",
        default="0.5,0.8,0.95",
        help="Comma-separated quantiles for piecewise_weighted_mae. Default: 0.5,0.8,0.95",
    )
    parser.add_argument(
        "--piecewise-weight-values",
        default="1,2,3,4",
        help="Comma-separated weights for piecewise_weighted_mae. Default: 1,2,3,4",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--inception-channels", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--max-samples",
        default="none",
        help="Use 'none' for the full day or pass an integer for a smaller debug run.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--standardize-inputs", action="store_true", help="Apply z-score standardization.")
    parser.add_argument("--log-volume-inputs", action="store_true", help="Apply log1p to raw LOB volumes.")
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Run the paper-style grid search over learning rate, weight decay, and batch size.",
    )
    parser.add_argument(
        "--grid-learning-rates",
        default="1e-4,1e-3",
        help="Comma-separated learning rates for --grid-search. Default: 1e-4,1e-3",
    )
    parser.add_argument(
        "--grid-weight-decays",
        default="1e-3,1e-2",
        help="Comma-separated weight decay values for --grid-search. Default: 1e-3,1e-2",
    )
    parser.add_argument(
        "--grid-batch-sizes",
        default="64,256,512",
        help="Comma-separated batch sizes for --grid-search. Default: 64,256,512",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    feature_sets = _parse_feature_sets(args.feature_sets)
    horizons = _parse_horizons(args.horizons)
    config = ExperimentConfig(
        orderbook_path=args.orderbook_path,
        message_path=args.message_path,
        data_dir=args.data_dir,
        tickers=_parse_optional_tickers(args.tickers),
        feature_set=feature_sets[0],
        n_levels=args.n_levels,
        resample_freq=_parse_optional_resample(args.resample_freq),
        event_sampling_rule=args.event_sampling_rule.lower(),
        price_move_threshold=args.price_move_threshold,
        price_move_threshold_mode=args.price_move_threshold_mode.lower(),
        keep_last_sampled_event=args.keep_last_sampled_event,
        window_size=args.window_size,
        horizon=args.horizon,
        target_clip=args.target_clip,
        split_strategy=args.split_strategy,
        rolling_period_count=args.rolling_period_count,
        rolling_train_periods=args.rolling_train_periods,
        rolling_val_periods=args.rolling_val_periods,
        rolling_test_periods=args.rolling_test_periods,
        rolling_step=args.rolling_step,
        rolling_num_folds=args.rolling_num_folds,
        standardize_inputs=args.standardize_inputs,
        log_volume_inputs=args.log_volume_inputs,
        progress_mode=args.progress_mode.lower(),
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        training_loss=args.training_loss,
        loss_weighting_scope=args.loss_weighting_scope,
        loss_weight_alpha=args.loss_weight_alpha,
        loss_weight_max=args.loss_weight_max,
        loss_weight_scale_quantile=args.loss_weight_scale_quantile,
        huber_delta_quantile=args.huber_delta_quantile,
        piecewise_weight_quantiles=_parse_float_tuple(args.piecewise_weight_quantiles, expected_length=3),
        piecewise_weight_values=_parse_float_tuple(args.piecewise_weight_values, expected_length=4),
        hidden_dim=args.hidden_dim,
        inception_channels=args.inception_channels,
        dropout=args.dropout,
        max_samples=_parse_optional_int(args.max_samples),
        seed=args.seed,
    )

    if horizons is not None:
        return run_horizon_sweep(
            base_config=config,
            feature_sets=feature_sets,
            output_dir=args.output_dir,
            horizons=horizons,
            grid_search=args.grid_search,
            learning_rates=_parse_float_grid(args.grid_learning_rates) if args.grid_search else None,
            weight_decays=_parse_float_grid(args.grid_weight_decays) if args.grid_search else None,
            batch_sizes=_parse_int_grid(args.grid_batch_sizes) if args.grid_search else None,
        )

    if args.grid_search:
        return run_hyperparameter_grid_search(
            base_config=config,
            feature_sets=feature_sets,
            output_dir=args.output_dir,
            learning_rates=_parse_float_grid(args.grid_learning_rates),
            weight_decays=_parse_float_grid(args.grid_weight_decays),
            batch_sizes=_parse_int_grid(args.grid_batch_sizes),
        )

    return train_feature_search(base_config=config, feature_sets=feature_sets, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
