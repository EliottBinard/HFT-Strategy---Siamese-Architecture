from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import chronological_cv_index_ranges, chronological_holdout_index_ranges, standardize_features
from .experiment import (
    _create_run_logger,
    _json_ready,
    _parse_float_tuple,
    _parse_optional_int,
    _parse_optional_resample,
    _parse_optional_tickers,
    _release_memory,
    build_model,
    get_device,
    prepare_sequence_data,
    save_training_artifact,
)
from .losses import prepare_loss_state, validate_loss_config
from .train import predict_model, train_model
from .utils import seed_everything


ALLOWED_TRAINING_LOSSES = ("mae", "weighted_mae", "weighted_huber", "piecewise_weighted_mae")
ALLOWED_OBJECTIVE_GROUPINGS = {"ticker", "dataset"}
ALLOWED_OBJECTIVE_SCORE_MODES = {
    "mean_validation_spearman",
    "stability_penalized",
    "train_gap_penalized",
    "stability_and_gap_penalized",
}


def _load_optuna():
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - depends on runtime
        raise ImportError(
            "Optuna is required for Bayesian hyperparameter optimization. "
            "Install it with `pip install optuna` in the training environment."
        ) from exc
    return optuna


def _parse_loss_choices(value: str) -> list[str]:
    losses = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [loss for loss in losses if loss not in ALLOWED_TRAINING_LOSSES]
    if invalid:
        raise ValueError(f"Unsupported training losses: {invalid}. Allowed values are {list(ALLOWED_TRAINING_LOSSES)}.")
    if not losses:
        raise ValueError("At least one training loss must be provided for Bayesian optimization.")
    return losses


def _parse_int_choices(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one integer choice must be provided.")
    return values


def _parse_float_choices(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one float choice must be provided.")
    return values


def _parse_bool_choices(value: str) -> list[bool]:
    values: list[bool] = []
    for item in value.split(","):
        text = item.strip().lower()
        if not text:
            continue
        if text in {"true", "1", "yes"}:
            values.append(True)
        elif text in {"false", "0", "no"}:
            values.append(False)
        else:
            raise ValueError(f"Unsupported boolean choice {item!r}. Use true/false.")
    if not values:
        raise ValueError("At least one boolean choice must be provided.")
    return values


def _dataset_group_label(dataset_id: object, grouping: str) -> str:
    dataset_text = str(dataset_id)
    if grouping == "dataset":
        return dataset_text
    return dataset_text.split("_", 1)[0]


def compute_grouped_ic(
    predictions: np.ndarray,
    targets: np.ndarray,
    dataset_ids: np.ndarray | None,
    grouping: str = "ticker",
    method: str = "spearman",
) -> dict[str, Any]:
    """Compute grouped IC values and their mean for one split."""

    if grouping not in ALLOWED_OBJECTIVE_GROUPINGS:
        raise ValueError(f"Unsupported grouping={grouping!r}. Allowed values are {sorted(ALLOWED_OBJECTIVE_GROUPINGS)}.")

    frame = pd.DataFrame(
        {
            "prediction": np.asarray(predictions, dtype=np.float64),
            "target": np.asarray(targets, dtype=np.float64),
            "dataset_id": np.asarray(dataset_ids, dtype=object) if dataset_ids is not None else np.repeat("all", len(targets)),
        }
    )
    frame["group"] = frame["dataset_id"].map(lambda value: _dataset_group_label(value, grouping))

    grouped_scores: dict[str, float | None] = {}
    for group_name, group_frame in frame.groupby("group", sort=True):
        if group_frame["prediction"].nunique() < 2 or group_frame["target"].nunique() < 2:
            grouped_scores[str(group_name)] = None
            continue
        score = group_frame["prediction"].corr(group_frame["target"], method=method)
        grouped_scores[str(group_name)] = None if pd.isna(score) else float(score)

    valid_scores = [score for score in grouped_scores.values() if score is not None and np.isfinite(score)]
    mean_score = float(np.mean(valid_scores)) if valid_scores else float("nan")
    std_score = float(np.std(valid_scores)) if len(valid_scores) > 1 else 0.0
    return {
        "method": method,
        "grouping": grouping,
        "mean": mean_score,
        "std": std_score,
        "by_group": grouped_scores,
        "valid_group_count": int(len(valid_scores)),
        "total_group_count": int(len(grouped_scores)),
    }


def compute_split_ic_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    dataset_ids: np.ndarray | None,
    grouping: str = "ticker",
) -> dict[str, Any]:
    """Compute Pearson and Spearman IC summaries for one split."""

    return {
        "spearman": compute_grouped_ic(predictions, targets, dataset_ids, grouping=grouping, method="spearman"),
        "pearson": compute_grouped_ic(predictions, targets, dataset_ids, grouping=grouping, method="pearson"),
    }


def _append_trial_record(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_ready(record)) + "\n")


def _load_trial_records(path: str | Path) -> dict[int, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}

    records: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        trial_number = int(record["trial_number"])
        records[trial_number] = record
    return records


def _write_trial_records(path: str | Path, records: dict[int, dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_records = [records[key] for key in sorted(records)]
    with path.open("w", encoding="utf-8") as handle:
        for record in ordered_records:
            handle.write(json.dumps(_json_ready(record)) + "\n")


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")


def _suggest_config(
    trial: Any,
    base_config: ExperimentConfig,
    training_losses: Sequence[str],
    search_space: dict[str, Any] | None = None,
) -> ExperimentConfig:
    search_space = search_space or {}
    training_loss = trial.suggest_categorical("training_loss", list(training_losses))
    use_zero_weight_decay_choices = list(search_space.get("use_zero_weight_decay_choices", [True, False]))
    use_zero_weight_decay = trial.suggest_categorical("use_zero_weight_decay", use_zero_weight_decay_choices)
    weight_decay = (
        0.0
        if use_zero_weight_decay
        else trial.suggest_float(
            "weight_decay",
            float(search_space.get("weight_decay_min", 1e-6)),
            float(search_space.get("weight_decay_max", 1e-2)),
            log=True,
        )
    )

    candidate = replace(
        base_config,
        learning_rate=trial.suggest_float(
            "learning_rate",
            float(search_space.get("learning_rate_min", 1e-5)),
            float(search_space.get("learning_rate_max", 3e-3)),
            log=True,
        ),
        weight_decay=float(weight_decay),
        batch_size=int(trial.suggest_categorical("batch_size", list(search_space.get("batch_size_choices", [32, 64, 128, 256])))),
        dropout=float(
            trial.suggest_float(
                "dropout",
                float(search_space.get("dropout_min", 0.0)),
                float(search_space.get("dropout_max", 0.4)),
            )
        ),
        hidden_dim=int(trial.suggest_categorical("hidden_dim", list(search_space.get("hidden_dim_choices", [64, 128, 256])))),
        inception_channels=int(
            trial.suggest_categorical("inception_channels", list(search_space.get("inception_channel_choices", [16, 32, 48])))
        ),
        standardize_inputs=bool(
            trial.suggest_categorical("standardize_inputs", list(search_space.get("standardize_inputs_choices", [False, True])))
        ),
        log_volume_inputs=bool(
            trial.suggest_categorical("log_volume_inputs", list(search_space.get("log_volume_inputs_choices", [False, True])))
        )
        if base_config.feature_set == "lob"
        else False,
        training_loss=training_loss,
    )

    if training_loss in {"weighted_mae", "weighted_huber"}:
        candidate = replace(
            candidate,
            loss_weight_alpha=float(
                trial.suggest_float(
                    "loss_weight_alpha",
                    float(search_space.get("loss_weight_alpha_min", 0.5)),
                    float(search_space.get("loss_weight_alpha_max", 4.0)),
                )
            ),
            loss_weight_max=float(
                trial.suggest_float(
                    "loss_weight_max",
                    float(search_space.get("loss_weight_max_min", 2.0)),
                    float(search_space.get("loss_weight_max_max", 8.0)),
                )
            ),
            loss_weight_scale_quantile=float(
                trial.suggest_float(
                    "loss_weight_scale_quantile",
                    float(search_space.get("loss_weight_scale_quantile_min", 0.5)),
                    float(search_space.get("loss_weight_scale_quantile_max", 0.9)),
                )
            ),
        )

    if training_loss == "weighted_huber":
        candidate = replace(
            candidate,
            huber_delta_quantile=float(
                trial.suggest_float(
                    "huber_delta_quantile",
                    float(search_space.get("huber_delta_quantile_min", 0.5)),
                    float(search_space.get("huber_delta_quantile_max", 0.9)),
                )
            ),
        )

    if training_loss == "piecewise_weighted_mae":
        mid_weight = float(
            trial.suggest_categorical("piecewise_mid_weight", list(search_space.get("piecewise_mid_weight_choices", [1.5, 2.0, 3.0])))
        )
        high_weight = float(
            trial.suggest_categorical("piecewise_high_weight", list(search_space.get("piecewise_high_weight_choices", [3.0, 4.0, 5.0])))
        )
        extreme_weight = float(
            trial.suggest_categorical(
                "piecewise_extreme_weight",
                list(search_space.get("piecewise_extreme_weight_choices", [4.0, 6.0, 8.0])),
            )
        )
        candidate = replace(
            candidate,
            piecewise_weight_values=(1.0, mid_weight, high_weight, extreme_weight),
        )

    return candidate


def _compute_split_counts(total: int, config: ExperimentConfig) -> dict[str, int]:
    train_end = int(total * config.train_fraction)
    val_count = int(total * config.val_fraction)
    test_count = total - train_end - val_count
    if train_end <= 0 or val_count <= 0 or test_count <= 0:
        raise ValueError(
            f"Invalid chronological fractions for total={total}: "
            f"train_fraction={config.train_fraction}, val_fraction={config.val_fraction}."
        )
    return {
        "train_count": int(train_end),
        "val_count": int(val_count),
        "test_count": int(test_count),
    }


def _slice_source_split(
    source_bundle: dict[str, Any],
    index_ranges: dict[str, int],
    include_test: bool = False,
) -> dict[str, np.ndarray]:
    split = {
        "train_x": source_bundle["x"][index_ranges["train_start"] : index_ranges["train_end"]],
        "train_y": source_bundle["y"][index_ranges["train_start"] : index_ranges["train_end"]],
        "train_ts": source_bundle["timestamps"][index_ranges["train_start"] : index_ranges["train_end"]],
        "train_dataset": source_bundle["dataset_ids"][index_ranges["train_start"] : index_ranges["train_end"]],
        "val_x": source_bundle["x"][index_ranges["val_start"] : index_ranges["val_end"]],
        "val_y": source_bundle["y"][index_ranges["val_start"] : index_ranges["val_end"]],
        "val_ts": source_bundle["timestamps"][index_ranges["val_start"] : index_ranges["val_end"]],
        "val_dataset": source_bundle["dataset_ids"][index_ranges["val_start"] : index_ranges["val_end"]],
    }
    if include_test:
        split.update(
            {
                "test_x": source_bundle["x"][index_ranges["test_start"] : index_ranges["test_end"]],
                "test_y": source_bundle["y"][index_ranges["test_start"] : index_ranges["test_end"]],
                "test_ts": source_bundle["timestamps"][index_ranges["test_start"] : index_ranges["test_end"]],
                "test_dataset": source_bundle["dataset_ids"][index_ranges["test_start"] : index_ranges["test_end"]],
            }
        )
    return split


def _combine_sliced_splits(source_splits: list[dict[str, np.ndarray]], include_test: bool = False) -> dict[str, np.ndarray]:
    combined: dict[str, np.ndarray] = {}
    for split_name in ("train", "val"):
        combined[f"{split_name}_x"] = np.concatenate([split[f"{split_name}_x"] for split in source_splits], axis=0).astype(np.float32)
        combined[f"{split_name}_y"] = np.concatenate([split[f"{split_name}_y"] for split in source_splits], axis=0).astype(np.float32)
        combined[f"{split_name}_ts"] = np.concatenate([split[f"{split_name}_ts"] for split in source_splits], axis=0)
        combined[f"{split_name}_dataset"] = np.concatenate([split[f"{split_name}_dataset"] for split in source_splits], axis=0)

    if include_test:
        combined["test_x"] = np.concatenate([split["test_x"] for split in source_splits], axis=0).astype(np.float32)
        combined["test_y"] = np.concatenate([split["test_y"] for split in source_splits], axis=0).astype(np.float32)
        combined["test_ts"] = np.concatenate([split["test_ts"] for split in source_splits], axis=0)
        combined["test_dataset"] = np.concatenate([split["test_dataset"] for split in source_splits], axis=0)

    return combined


def _prepare_split_metadata(
    base_metadata: dict[str, Any],
    split: dict[str, np.ndarray],
    split_strategy: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = dict(base_metadata)
    metadata["split_strategy"] = split_strategy
    metadata["train_count"] = int(len(split["train_y"]))
    metadata["val_count"] = int(len(split["val_y"]))
    metadata["test_count"] = int(len(split["test_y"])) if "test_y" in split else 0
    if extra:
        metadata.update(extra)
    return metadata


def _compute_regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    errors = predictions - targets
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors**2))

    target_mean = float(targets.mean()) if len(targets) else 0.0
    baseline = np.full_like(targets, fill_value=target_mean)
    baseline_mse = float(np.mean((targets - baseline) ** 2))
    ros2 = 1.0 - (mse / baseline_mse if baseline_mse > 0.0 else 0.0)

    centered_targets = targets - target_mean
    denom = float(np.sum(centered_targets**2))
    r2 = 1.0 - (float(np.sum(errors**2)) / denom if denom > 0.0 else 0.0)
    return {
        "mae": mae,
        "mse": mse,
        "r2": float(r2),
        "ros2": float(ros2),
    }


def _evaluate_split_predictions(
    predictions: np.ndarray,
    targets: np.ndarray,
    dataset_ids: np.ndarray | None,
    grouping: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    metrics = _compute_regression_metrics(targets, predictions)
    ic_metrics = compute_split_ic_metrics(predictions, targets, dataset_ids, grouping=grouping)
    metrics["spearman_ic"] = float(ic_metrics["spearman"]["mean"])
    metrics["pearson_ic"] = float(ic_metrics["pearson"]["mean"])
    return metrics, ic_metrics


def _run_training_job_on_explicit_split(
    config: ExperimentConfig,
    split: dict[str, np.ndarray],
    metadata: dict[str, Any],
    objective_grouping: str,
    show_progress: bool = False,
    log_fn: Any = None,
) -> dict[str, Any]:
    validate_loss_config(config)
    seed_everything(config.seed)
    device = get_device()

    working_split = {key: value for key, value in split.items()}
    if config.standardize_inputs:
        working_split, mean, std = standardize_features(working_split)
    else:
        mean = std = None

    model = build_model(config, total_feature_dim=working_split["train_x"].shape[-1], device=device)
    loss_state = prepare_loss_state(working_split, config)

    train_start = perf_counter()
    history = train_model(
        model=model,
        split=working_split,
        config=config,
        device=device,
        show_progress=show_progress,
        loss_state=loss_state,
        log_fn=log_fn,
    )
    train_seconds = perf_counter() - train_start

    train_predictions = predict_model(model, working_split["train_x"], config.batch_size, device, show_progress=False, description="Train predictions")
    val_predictions = predict_model(model, working_split["val_x"], config.batch_size, device, show_progress=False, description="Validation predictions")
    train_metrics, train_ic = _evaluate_split_predictions(
        train_predictions,
        working_split["train_y"],
        working_split.get("train_dataset"),
        grouping=objective_grouping,
    )
    validation_metrics, validation_ic = _evaluate_split_predictions(
        val_predictions,
        working_split["val_y"],
        working_split.get("val_dataset"),
        grouping=objective_grouping,
    )

    test_predictions = None
    test_metrics = None
    test_ic = None
    if "test_x" in working_split:
        test_predictions = predict_model(
            model,
            working_split["test_x"],
            config.batch_size,
            device,
            show_progress=False,
            description="Test predictions",
        )
        test_metrics, test_ic = _evaluate_split_predictions(
            test_predictions,
            working_split["test_y"],
            working_split.get("test_dataset"),
            grouping=objective_grouping,
        )

    results = {
        "config": asdict(config),
        "device": str(device),
        "metadata": metadata,
        "history": history,
        "normalization": {
            "standardize_inputs": config.standardize_inputs,
            "feature_mean_shape": list(mean.shape) if mean is not None else None,
            "feature_std_shape": list(std.shape) if std is not None else None,
        },
        "training_loss": loss_state["summary"],
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "train_ic": train_ic,
        "validation_ic": validation_ic,
        "timing": {
            "train_seconds": train_seconds,
            "total_seconds": train_seconds,
        },
    }
    if test_metrics is not None:
        results["test_metrics"] = test_metrics
        results["test_ic"] = test_ic

    return {
        "model": model,
        "results": results,
        "split": working_split,
        "normalization": {
            "standardize_inputs": config.standardize_inputs,
            "mean": mean,
            "std": std,
            "feature_mean_shape": list(mean.shape) if mean is not None else None,
            "feature_std_shape": list(std.shape) if std is not None else None,
        },
        "train_predictions": train_predictions,
        "val_predictions": val_predictions,
        "test_predictions": test_predictions,
    }


def _mean_metric_dicts(metric_dicts: Sequence[dict[str, float]]) -> dict[str, float]:
    if not metric_dicts:
        return {}
    keys = metric_dicts[0].keys()
    return {key: float(np.mean([metrics[key] for metrics in metric_dicts])) for key in keys}


def _build_cv_folds(
    sequence_bundle: dict[str, Any],
    base_config: ExperimentConfig,
    num_folds: int,
    embargo_steps: int,
    min_train_count: int | None,
) -> list[dict[str, Any]]:
    source_bundles: list[dict[str, Any]] = sequence_bundle["source_bundles"]
    per_source_ranges: list[list[dict[str, int]]] = []

    for source_bundle in source_bundles:
        counts = _compute_split_counts(len(source_bundle["y"]), base_config)
        per_source_ranges.append(
            chronological_cv_index_ranges(
                total=len(source_bundle["y"]),
                val_count=counts["val_count"],
                test_count=counts["test_count"],
                num_folds=num_folds,
                embargo_steps=embargo_steps,
                min_train_count=min_train_count,
            )
        )

    available_fold_count = min(len(ranges) for ranges in per_source_ranges)
    if available_fold_count <= 0:
        raise ValueError("No common chronological CV folds are available across the selected datasets.")

    combined_folds: list[dict[str, Any]] = []
    for fold_index in range(available_fold_count):
        source_splits = [
            _slice_source_split(source_bundle, index_ranges=source_ranges[fold_index], include_test=False)
            for source_bundle, source_ranges in zip(source_bundles, per_source_ranges, strict=False)
        ]
        combined_folds.append(
            {
                "fold_index": fold_index,
                "split": _combine_sliced_splits(source_splits, include_test=False),
            }
        )
    return combined_folds


def _build_holdout_split(
    sequence_bundle: dict[str, Any],
    base_config: ExperimentConfig,
    embargo_steps: int,
    min_train_count: int | None,
) -> dict[str, np.ndarray]:
    source_bundles: list[dict[str, Any]] = sequence_bundle["source_bundles"]
    source_splits: list[dict[str, np.ndarray]] = []

    for source_bundle in source_bundles:
        counts = _compute_split_counts(len(source_bundle["y"]), base_config)
        index_ranges = chronological_holdout_index_ranges(
            total=len(source_bundle["y"]),
            val_count=counts["val_count"],
            test_count=counts["test_count"],
            embargo_steps=embargo_steps,
            min_train_count=min_train_count or 1,
        )
        source_splits.append(_slice_source_split(source_bundle, index_ranges=index_ranges, include_test=True))

    return _combine_sliced_splits(source_splits, include_test=True)


def _score_objective(
    mean_validation_spearman: float,
    validation_fold_std: float,
    mean_train_spearman: float,
    stability_penalty_alpha: float,
    train_gap_penalty_beta: float,
    score_mode: str,
) -> tuple[float, dict[str, float]]:
    if not np.isfinite(mean_validation_spearman) or not np.isfinite(mean_train_spearman):
        score = -1.0
        return score, {
            "mean_validation_spearman": float(mean_validation_spearman),
            "validation_fold_std": float(validation_fold_std),
            "mean_train_spearman": float(mean_train_spearman),
            "train_validation_gap": float("nan"),
            "stability_penalty": float("nan"),
            "train_gap_penalty": float("nan"),
            "score": score,
        }

    gap = float(max(0.0, mean_train_spearman - mean_validation_spearman))
    stability_penalty = float(max(0.0, stability_penalty_alpha) * max(0.0, validation_fold_std))
    train_gap_penalty = float(max(0.0, train_gap_penalty_beta) * gap)

    if score_mode == "mean_validation_spearman":
        score = float(mean_validation_spearman)
    elif score_mode == "stability_penalized":
        score = float(mean_validation_spearman - stability_penalty)
    elif score_mode == "train_gap_penalized":
        score = float(mean_validation_spearman - train_gap_penalty)
    elif score_mode == "stability_and_gap_penalized":
        score = float(mean_validation_spearman - stability_penalty - train_gap_penalty)
    else:
        raise ValueError(
            f"Unsupported objective score mode {score_mode!r}. "
            f"Allowed values are {sorted(ALLOWED_OBJECTIVE_SCORE_MODES)}."
        )

    return score, {
        "mean_validation_spearman": float(mean_validation_spearman),
        "validation_fold_std": float(validation_fold_std),
        "mean_train_spearman": float(mean_train_spearman),
        "train_validation_gap": gap,
        "stability_penalty": stability_penalty,
        "train_gap_penalty": train_gap_penalty,
        "score": score,
    }


def run_bayesian_optimization(
    base_config: ExperimentConfig,
    output_dir: str | Path,
    training_losses: Sequence[str] = ALLOWED_TRAINING_LOSSES,
    search_space: dict[str, Any] | None = None,
    objective_grouping: str = "ticker",
    objective_score_mode: str = "stability_and_gap_penalized",
    stability_penalty_alpha: float = 0.25,
    train_gap_penalty_beta: float = 0.5,
    cv_num_folds: int = 3,
    embargo_steps: int | None = None,
    min_train_count: int | None = None,
    n_trials: int = 30,
    timeout_minutes: float | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run additive Bayesian optimization on top of the existing training pipeline."""

    if base_config.split_strategy != "chronological":
        raise ValueError("Bayesian optimization currently supports split_strategy='chronological' only.")
    if objective_grouping not in ALLOWED_OBJECTIVE_GROUPINGS:
        raise ValueError(
            f"Unsupported objective_grouping={objective_grouping!r}. "
            f"Allowed values are {sorted(ALLOWED_OBJECTIVE_GROUPINGS)}."
        )
    if objective_score_mode not in ALLOWED_OBJECTIVE_SCORE_MODES:
        raise ValueError(
            f"Unsupported objective_score_mode={objective_score_mode!r}. "
            f"Allowed values are {sorted(ALLOWED_OBJECTIVE_SCORE_MODES)}."
        )

    optuna = _load_optuna()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = _create_run_logger(output_dir=output_dir, log_name="tuning.log", echo=show_progress)
    logger.log(
        f"[tuning] feature_set={base_config.feature_set} horizon={base_config.horizon} "
        f"score_mode={objective_score_mode} grouping={objective_grouping}"
    )
    search_space = search_space or {}
    logger.file_only(f"[tuning] search_space={json.dumps(_json_ready(search_space), sort_keys=True)}")

    trials_path = output_dir / "trials.jsonl"
    summary_path = output_dir / "bayes_search_summary.json"
    best_trial_summary_path = output_dir / "best_trial_summary.json"
    best_cv_summary_path = output_dir / "best_cv_trial_summary.json"
    resume_state_path = output_dir / "resume_state.json"
    study_db_path = output_dir / "optuna_study.db"
    study_storage = f"sqlite:///{study_db_path.resolve().as_posix()}"
    study_name = "siamese_lobster_bayes_search"
    existing_trial_records = _load_trial_records(trials_path)

    resolved_embargo_steps = max(base_config.window_size, base_config.horizon) if embargo_steps is None else int(embargo_steps)
    sequence_bundle = prepare_sequence_data(base_config, show_progress=False)
    base_metadata: dict[str, Any] = sequence_bundle["metadata"]
    cv_folds = _build_cv_folds(
        sequence_bundle=sequence_bundle,
        base_config=base_config,
        num_folds=cv_num_folds,
        embargo_steps=resolved_embargo_steps,
        min_train_count=min_train_count,
    )
    holdout_split = _build_holdout_split(
        sequence_bundle=sequence_bundle,
        base_config=base_config,
        embargo_steps=resolved_embargo_steps,
        min_train_count=min_train_count,
    )

    logger.log(
        f"[tuning] datasets={base_metadata['dataset_count']} tickers={','.join(base_metadata['tickers'])} "
        f"cv_folds={len(cv_folds)} embargo_steps={resolved_embargo_steps} "
        f"windows={base_metadata['window_count']}"
    )

    completed_existing = [record for record in existing_trial_records.values() if record.get("status") == "completed"]
    if completed_existing:
        best_existing_record = max(completed_existing, key=lambda record: float(record["objective_value"]))
        best_seen = {
            "trial_number": int(best_existing_record["trial_number"]),
            "score": float(best_existing_record["objective_value"]),
        }
    else:
        best_seen = {"trial_number": None, "score": float("-inf")}

    def persist_resume_state(best_record: dict[str, Any] | None = None) -> None:
        payload = {
            "study_storage": study_storage,
            "study_name": study_name,
            "requested_trial_budget": int(n_trials),
            "existing_trial_record_count": int(len(existing_trial_records)),
            "best_trial_number": None if best_seen["trial_number"] is None else int(best_seen["trial_number"]),
            "best_score": None if not np.isfinite(best_seen["score"]) else float(best_seen["score"]),
            "objective_grouping": objective_grouping,
            "objective_score_mode": objective_score_mode,
            "cv_fold_count": int(len(cv_folds)),
            "embargo_steps": int(resolved_embargo_steps),
            "search_space": search_space,
            "best_cv_summary_path": str(best_cv_summary_path) if best_record is not None else (str(best_cv_summary_path) if best_cv_summary_path.exists() else None),
        }
        if best_record is not None:
            payload["best_cv_trial_summary"] = best_record
        _write_json(resume_state_path, payload)

    if completed_existing:
        _write_trial_records(trials_path, existing_trial_records)
        _write_json(best_cv_summary_path, best_existing_record)
        persist_resume_state(best_existing_record)
        logger.log(
            f"[resume] found {len(existing_trial_records)} saved trial records; "
            f"best_cv_trial={best_seen['trial_number']} score={best_seen['score']:.6f}"
        )
    else:
        persist_resume_state(None)

    def objective(trial: Any) -> float:
        candidate = _suggest_config(
            trial,
            base_config=base_config,
            training_losses=training_losses,
            search_space=search_space,
        )
        logger.log(
            f"=== Bayesian trial {trial.number + 1}/{n_trials} "
            f"loss={candidate.training_loss} lr={candidate.learning_rate:.2e} "
            f"wd={candidate.weight_decay:.2e} batch={candidate.batch_size} ==="
        )

        trial_start = perf_counter()
        fold_summaries: list[dict[str, Any]] = []
        train_metric_dicts: list[dict[str, float]] = []
        validation_metric_dicts: list[dict[str, float]] = []
        train_spearman_scores: list[float] = []
        validation_spearman_scores: list[float] = []
        train_pearson_scores: list[float] = []
        validation_pearson_scores: list[float] = []

        try:
            for fold in cv_folds:
                fold_metadata = _prepare_split_metadata(
                    base_metadata,
                    fold["split"],
                    split_strategy="chronological_cv",
                    extra={
                        "fold_index": int(fold["fold_index"]),
                        "cv_fold_count": int(len(cv_folds)),
                        "embargo_steps": int(resolved_embargo_steps),
                    },
                )
                training_job = _run_training_job_on_explicit_split(
                    config=candidate,
                    split=fold["split"],
                    metadata=fold_metadata,
                    objective_grouping=objective_grouping,
                    show_progress=False,
                    log_fn=logger.file_only,
                )
                train_ic = training_job["results"]["train_ic"]
                validation_ic = training_job["results"]["validation_ic"]
                train_metrics = training_job["results"]["train_metrics"]
                validation_metrics = training_job["results"]["validation_metrics"]

                train_metric_dicts.append(train_metrics)
                validation_metric_dicts.append(validation_metrics)
                train_spearman_scores.append(float(train_ic["spearman"]["mean"]))
                validation_spearman_scores.append(float(validation_ic["spearman"]["mean"]))
                train_pearson_scores.append(float(train_ic["pearson"]["mean"]))
                validation_pearson_scores.append(float(validation_ic["pearson"]["mean"]))

                fold_summaries.append(
                    {
                        "fold_index": int(fold["fold_index"]),
                        "train_metrics": train_metrics,
                        "validation_metrics": validation_metrics,
                        "train_ic": train_ic,
                        "validation_ic": validation_ic,
                        "timing": training_job["results"]["timing"],
                    }
                )
                logger.file_only(
                    f"[trial {trial.number}] fold={int(fold['fold_index']) + 1}/{len(cv_folds)} "
                    f"train_spearman={train_ic['spearman']['mean']:.6f} "
                    f"val_spearman={validation_ic['spearman']['mean']:.6f} "
                    f"val_mae={validation_metrics['mae']:.6f}"
                )

                del training_job
                _release_memory(get_device())

            mean_train_spearman = float(np.mean(train_spearman_scores))
            mean_validation_spearman = float(np.mean(validation_spearman_scores))
            validation_fold_std = float(np.std(validation_spearman_scores)) if len(validation_spearman_scores) > 1 else 0.0
            objective_value, objective_components = _score_objective(
                mean_validation_spearman=mean_validation_spearman,
                validation_fold_std=validation_fold_std,
                mean_train_spearman=mean_train_spearman,
                stability_penalty_alpha=stability_penalty_alpha,
                train_gap_penalty_beta=train_gap_penalty_beta,
                score_mode=objective_score_mode,
            )

            trial_seconds = perf_counter() - trial_start
            record = {
                "trial_number": int(trial.number),
                "status": "completed",
                "objective_value": float(objective_value),
                "objective_metric": "validation_spearman_ic",
                "objective_grouping": objective_grouping,
                "objective_score_mode": objective_score_mode,
                "objective_components": objective_components,
                "cv_metrics": {
                    "fold_count": int(len(cv_folds)),
                    "mean_train_spearman_ic": mean_train_spearman,
                    "mean_validation_spearman_ic": mean_validation_spearman,
                    "mean_train_pearson_ic": float(np.mean(train_pearson_scores)),
                    "mean_validation_pearson_ic": float(np.mean(validation_pearson_scores)),
                    "validation_spearman_fold_std": validation_fold_std,
                    "train_validation_gap": float(max(0.0, mean_train_spearman - mean_validation_spearman)),
                },
                "train_metrics": _mean_metric_dicts(train_metric_dicts),
                "validation_metrics": _mean_metric_dicts(validation_metric_dicts),
                "folds": fold_summaries,
                "timing": {
                    "trial_seconds": float(trial_seconds),
                    "trial_minutes": float(trial_seconds / 60.0),
                },
                "config": asdict(candidate),
                "params": dict(trial.params),
            }
            existing_trial_records[int(trial.number)] = record
            _write_trial_records(trials_path, existing_trial_records)

            if objective_value > best_seen["score"]:
                best_seen["score"] = objective_value
                best_seen["trial_number"] = int(trial.number)
                _write_json(best_cv_summary_path, record)
                persist_resume_state(record)
                logger.log(
                    f"[best cv] trial={trial.number} score={objective_value:.6f} "
                    f"val_spearman={mean_validation_spearman:.6f} "
                    f"std={validation_fold_std:.6f} gap={record['cv_metrics']['train_validation_gap']:.6f}"
                )
            else:
                persist_resume_state(None)

            logger.log(
                f"[trial {trial.number}] score={objective_value:.6f} "
                f"val_spearman={mean_validation_spearman:.6f} "
                f"train_spearman={mean_train_spearman:.6f} "
                f"val_mae={record['validation_metrics']['mae']:.6f}"
            )
            return objective_value

        except Exception as exc:
            trial_seconds = perf_counter() - trial_start
            failed_record = {
                "trial_number": int(trial.number),
                "status": "failed",
                "objective_value": -1.0,
                "objective_metric": "validation_spearman_ic",
                "objective_grouping": objective_grouping,
                "objective_score_mode": objective_score_mode,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "config": asdict(candidate),
                "params": dict(trial.params),
                "timing": {
                    "trial_seconds": float(trial_seconds),
                    "trial_minutes": float(trial_seconds / 60.0),
                },
            }
            existing_trial_records[int(trial.number)] = failed_record
            _write_trial_records(trials_path, existing_trial_records)
            persist_resume_state(None)
            logger.log(f"[trial {trial.number}] failed: {exc!r}")
            _release_memory(get_device())
            return -1.0

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=base_config.seed),
        storage=study_storage,
        study_name=study_name,
        load_if_exists=True,
    )
    existing_study_trials = len(study.trials)
    remaining_trials = max(0, int(n_trials) - existing_study_trials)
    logger.log(
        f"[resume] study_storage={study_db_path.name} existing_trials={existing_study_trials} "
        f"remaining_trials={remaining_trials}"
    )
    timeout_seconds = None if timeout_minutes is None else float(timeout_minutes) * 60.0
    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials, timeout=timeout_seconds)
    else:
        logger.log("[resume] requested trial budget already reached; skipping new optimization trials.")

    completed_records = [record for record in existing_trial_records.values() if record.get("status") == "completed"]
    if not completed_records:
        raise RuntimeError("Bayesian optimization did not complete any successful trials.")

    best_trial_record = max(completed_records, key=lambda record: float(record["objective_value"]))
    best_config = ExperimentConfig(**best_trial_record["config"])
    logger.log(
        f"[selection] best_cv_trial={best_trial_record['trial_number']} "
        f"score={best_trial_record['objective_value']:.6f}"
    )

    final_metadata = _prepare_split_metadata(
        base_metadata,
        holdout_split,
        split_strategy="chronological_holdout",
        extra={
            "embargo_steps": int(resolved_embargo_steps),
            "cv_fold_count": int(len(cv_folds)),
            "tuning_objective_grouping": objective_grouping,
            "tuning_objective_score_mode": objective_score_mode,
            "stability_penalty_alpha": float(stability_penalty_alpha),
            "train_gap_penalty_beta": float(train_gap_penalty_beta),
        },
    )
    final_training_job = _run_training_job_on_explicit_split(
        config=best_config,
        split=holdout_split,
        metadata=final_metadata,
        objective_grouping=objective_grouping,
        show_progress=False,
        log_fn=logger.file_only,
    )
    best_checkpoint_path = save_training_artifact(output_dir / "best_model.pt", final_training_job)

    best_trial_summary = {
        "trial_number": int(best_trial_record["trial_number"]),
        "objective_metric": "validation_spearman_ic",
        "objective_grouping": objective_grouping,
        "objective_score_mode": objective_score_mode,
        "objective_value": float(best_trial_record["objective_value"]),
        "objective_components": best_trial_record["objective_components"],
        "cv_metrics": best_trial_record["cv_metrics"],
        "cv_train_metrics": best_trial_record["train_metrics"],
        "cv_validation_metrics": best_trial_record["validation_metrics"],
        "cv_folds": best_trial_record["folds"],
        "holdout_train_ic": final_training_job["results"]["train_ic"],
        "holdout_validation_ic": final_training_job["results"]["validation_ic"],
        "holdout_test_ic": final_training_job["results"]["test_ic"],
        "train_metrics": final_training_job["results"]["train_metrics"],
        "validation_metrics": final_training_job["results"]["validation_metrics"],
        "test_metrics": final_training_job["results"]["test_metrics"],
        "timing": {
            "search_trial_seconds": best_trial_record["timing"]["trial_seconds"],
            "search_trial_minutes": best_trial_record["timing"]["trial_minutes"],
            "final_train_seconds": final_training_job["results"]["timing"]["train_seconds"],
            "final_total_seconds": final_training_job["results"]["timing"]["total_seconds"],
        },
        "config": asdict(best_config),
        "best_model_path": str(best_checkpoint_path),
    }
    best_trial_summary_path.write_text(json.dumps(_json_ready(best_trial_summary), indent=2), encoding="utf-8")

    summary = {
        "search_type": "bayesian_optimization",
        "objective_metric": "validation_spearman_ic",
        "objective_grouping": objective_grouping,
        "objective_score_mode": objective_score_mode,
        "search_space": search_space,
        "stability_penalty_alpha": float(stability_penalty_alpha),
        "train_gap_penalty_beta": float(train_gap_penalty_beta),
        "cv_fold_count": int(len(cv_folds)),
        "embargo_steps": int(resolved_embargo_steps),
        "trial_count": int(n_trials),
        "completed_trial_count": int(len(completed_records)),
        "study_trial_count": int(len(study.trials)),
        "study_storage": str(study_db_path),
        "study_name": study_name,
        "best_trial_number": int(best_trial_record["trial_number"]),
        "best_value": float(best_trial_record["objective_value"]),
        "best_params": best_trial_record["params"],
        "best_checkpoint_path": str(best_checkpoint_path),
        "best_cv_summary_path": str(best_cv_summary_path),
        "resume_state_path": str(resume_state_path),
        "best_trial_summary_path": str(best_trial_summary_path),
        "best_trial_summary": best_trial_summary,
    }
    _write_json(summary_path, summary)
    persist_resume_state(best_trial_record)

    logger.log(
        f"[done] best_cv_trial={best_trial_record['trial_number']} "
        f"score={best_trial_record['objective_value']:.6f} "
        f"holdout_test_spearman={final_training_job['results']['test_ic']['spearman']['mean']:.6f}"
    )
    logger.log(f"Saved Bayesian optimization summary to {summary_path}")
    _release_memory(get_device())
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bayesian hyperparameter optimization for the Siamese CNN-LSTM.")
    parser.add_argument("--orderbook-path", type=str, default=None, help="Path to one LOBSTER orderbook CSV.")
    parser.add_argument("--message-path", type=str, default=None, help="Path to one LOBSTER message CSV.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing multiple LOBSTER CSV pairs.")
    parser.add_argument("--tickers", type=_parse_optional_tickers, default=None, help="Comma-separated tickers to include.")
    parser.add_argument("--output-dir", type=str, default="models/bayes_search", help="Directory for tuning outputs.")
    parser.add_argument("--feature-set", choices=["lob", "ofi"], default="lob")
    parser.add_argument("--n-levels", type=int, default=10)
    parser.add_argument(
        "--resample-freq",
        type=_parse_optional_resample,
        default=None,
        help="Optional pandas resample frequency. Use 'event' or 'none' to keep event time.",
    )
    parser.add_argument(
        "--event-sampling-rule",
        choices=["all_ticks", "price_move"],
        default="all_ticks",
        help="Optional event-selection rule applied after loading the raw event-time LOB.",
    )
    parser.add_argument(
        "--price-move-threshold",
        type=float,
        default=None,
        help="Threshold used when event-sampling-rule='price_move'.",
    )
    parser.add_argument(
        "--price-move-threshold-mode",
        choices=["absolute", "spread_multiple", "mid_bps"],
        default="absolute",
        help="How to interpret price-move-threshold.",
    )
    parser.add_argument(
        "--keep-last-sampled-event",
        action="store_true",
        help="Keep the final event in each sampled sequence even if it misses the threshold.",
    )
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--target-clip", type=float, default=1.0)
    parser.add_argument("--split-strategy", choices=["chronological"], default="chronological")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--progress-mode", choices=["epoch", "batch"], default="epoch")
    parser.add_argument(
        "--max-samples",
        type=_parse_optional_int,
        default=None,
        help="Optional cap on the number of rolling windows per dataset. Use 'none' to keep everything.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--loss-weighting-scope", choices=["global", "ticker"], default="ticker")
    parser.add_argument("--piecewise-weight-quantiles", type=lambda value: _parse_float_tuple(value, 3), default=(0.5, 0.8, 0.95))
    parser.add_argument("--piecewise-weight-values", type=lambda value: _parse_float_tuple(value, 4), default=(1.0, 2.0, 3.0, 4.0))

    parser.add_argument(
        "--training-loss-choices",
        type=_parse_loss_choices,
        default=list(ALLOWED_TRAINING_LOSSES),
        help="Comma-separated subset of training losses to explore.",
    )
    parser.add_argument("--batch-size-choices", type=_parse_int_choices, default=[32, 64, 128, 256])
    parser.add_argument("--hidden-dim-choices", type=_parse_int_choices, default=[64, 128, 256])
    parser.add_argument("--inception-channel-choices", type=_parse_int_choices, default=[16, 32, 48])
    parser.add_argument("--standardize-inputs-choices", type=_parse_bool_choices, default=[False, True])
    parser.add_argument("--log-volume-inputs-choices", type=_parse_bool_choices, default=[False, True])
    parser.add_argument("--use-zero-weight-decay-choices", type=_parse_bool_choices, default=[True, False])
    parser.add_argument("--learning-rate-min", type=float, default=1e-5)
    parser.add_argument("--learning-rate-max", type=float, default=3e-3)
    parser.add_argument("--weight-decay-min", type=float, default=1e-6)
    parser.add_argument("--weight-decay-max", type=float, default=1e-2)
    parser.add_argument("--dropout-min", type=float, default=0.0)
    parser.add_argument("--dropout-max", type=float, default=0.4)
    parser.add_argument("--loss-weight-alpha-min", type=float, default=0.5)
    parser.add_argument("--loss-weight-alpha-max", type=float, default=4.0)
    parser.add_argument("--loss-weight-max-min", type=float, default=2.0)
    parser.add_argument("--loss-weight-max-max", type=float, default=8.0)
    parser.add_argument("--loss-weight-scale-quantile-min", type=float, default=0.5)
    parser.add_argument("--loss-weight-scale-quantile-max", type=float, default=0.9)
    parser.add_argument("--huber-delta-quantile-min", type=float, default=0.5)
    parser.add_argument("--huber-delta-quantile-max", type=float, default=0.9)
    parser.add_argument("--piecewise-mid-weight-choices", type=_parse_float_choices, default=[1.5, 2.0, 3.0])
    parser.add_argument("--piecewise-high-weight-choices", type=_parse_float_choices, default=[3.0, 4.0, 5.0])
    parser.add_argument("--piecewise-extreme-weight-choices", type=_parse_float_choices, default=[4.0, 6.0, 8.0])
    parser.add_argument("--objective-grouping", choices=sorted(ALLOWED_OBJECTIVE_GROUPINGS), default="ticker")
    parser.add_argument(
        "--objective-score-mode",
        choices=sorted(ALLOWED_OBJECTIVE_SCORE_MODES),
        default="stability_and_gap_penalized",
        help="How to convert CV validation Spearman IC into the scalar optimization score.",
    )
    parser.add_argument(
        "--stability-penalty-alpha",
        type=float,
        default=0.25,
        help="Penalty multiplier for the standard deviation of validation Spearman IC across folds.",
    )
    parser.add_argument(
        "--train-gap-penalty-beta",
        type=float,
        default=0.5,
        help="Penalty multiplier for max(0, mean_train_spearman - mean_validation_spearman).",
    )
    parser.add_argument("--cv-num-folds", type=int, default=3, help="Number of chronological validation folds to average.")
    parser.add_argument(
        "--embargo-steps",
        type=_parse_optional_int,
        default=None,
        help="Optional embargo gap between train/validation/test in sampled steps. Defaults to max(window_size, horizon).",
    )
    parser.add_argument(
        "--min-train-count",
        type=_parse_optional_int,
        default=None,
        help="Optional minimum training-window count required for each CV fold.",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--timeout-minutes", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = ExperimentConfig(
        orderbook_path=args.orderbook_path,
        message_path=args.message_path,
        data_dir=args.data_dir,
        tickers=args.tickers,
        feature_set=args.feature_set,
        n_levels=args.n_levels,
        resample_freq=args.resample_freq,
        event_sampling_rule=args.event_sampling_rule,
        price_move_threshold=args.price_move_threshold,
        price_move_threshold_mode=args.price_move_threshold_mode,
        keep_last_sampled_event=bool(args.keep_last_sampled_event),
        window_size=args.window_size,
        horizon=args.horizon,
        target_clip=args.target_clip,
        split_strategy=args.split_strategy,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
        progress_mode=args.progress_mode.lower(),
        max_samples=args.max_samples,
        seed=args.seed,
        loss_weighting_scope=args.loss_weighting_scope,
        piecewise_weight_quantiles=tuple(float(value) for value in args.piecewise_weight_quantiles),
        piecewise_weight_values=tuple(float(value) for value in args.piecewise_weight_values),
    )

    search_space = {
        "batch_size_choices": list(args.batch_size_choices),
        "hidden_dim_choices": list(args.hidden_dim_choices),
        "inception_channel_choices": list(args.inception_channel_choices),
        "standardize_inputs_choices": list(args.standardize_inputs_choices),
        "log_volume_inputs_choices": list(args.log_volume_inputs_choices),
        "use_zero_weight_decay_choices": list(args.use_zero_weight_decay_choices),
        "learning_rate_min": float(args.learning_rate_min),
        "learning_rate_max": float(args.learning_rate_max),
        "weight_decay_min": float(args.weight_decay_min),
        "weight_decay_max": float(args.weight_decay_max),
        "dropout_min": float(args.dropout_min),
        "dropout_max": float(args.dropout_max),
        "loss_weight_alpha_min": float(args.loss_weight_alpha_min),
        "loss_weight_alpha_max": float(args.loss_weight_alpha_max),
        "loss_weight_max_min": float(args.loss_weight_max_min),
        "loss_weight_max_max": float(args.loss_weight_max_max),
        "loss_weight_scale_quantile_min": float(args.loss_weight_scale_quantile_min),
        "loss_weight_scale_quantile_max": float(args.loss_weight_scale_quantile_max),
        "huber_delta_quantile_min": float(args.huber_delta_quantile_min),
        "huber_delta_quantile_max": float(args.huber_delta_quantile_max),
        "piecewise_mid_weight_choices": list(args.piecewise_mid_weight_choices),
        "piecewise_high_weight_choices": list(args.piecewise_high_weight_choices),
        "piecewise_extreme_weight_choices": list(args.piecewise_extreme_weight_choices),
    }

    return run_bayesian_optimization(
        base_config=config,
        output_dir=args.output_dir,
        training_losses=args.training_loss_choices,
        search_space=search_space,
        objective_grouping=args.objective_grouping,
        objective_score_mode=args.objective_score_mode,
        stability_penalty_alpha=args.stability_penalty_alpha,
        train_gap_penalty_beta=args.train_gap_penalty_beta,
        cv_num_folds=args.cv_num_folds,
        embargo_steps=args.embargo_steps,
        min_train_count=args.min_train_count,
        n_trials=args.n_trials,
        timeout_minutes=args.timeout_minutes,
        show_progress=True,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
