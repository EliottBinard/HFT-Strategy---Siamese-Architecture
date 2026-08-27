from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .config import ExperimentConfig

_EPSILON = 1e-6
_SUPPORTED_LOSSES = {"mae", "weighted_mae", "weighted_huber", "piecewise_weighted_mae"}
_SUPPORTED_SCOPES = {"global", "ticker"}


def validate_loss_config(config: ExperimentConfig) -> None:
    """Validate loss-related config values early so bad runs fail clearly."""

    if config.training_loss not in _SUPPORTED_LOSSES:
        raise ValueError(
            f"Unsupported training_loss={config.training_loss!r}. "
            f"Allowed values are {sorted(_SUPPORTED_LOSSES)}."
        )
    if config.loss_weighting_scope not in _SUPPORTED_SCOPES:
        raise ValueError(
            f"Unsupported loss_weighting_scope={config.loss_weighting_scope!r}. "
            f"Allowed values are {sorted(_SUPPORTED_SCOPES)}."
        )
    if config.loss_weight_alpha < 0:
        raise ValueError("loss_weight_alpha must be non-negative.")
    if config.loss_weight_max < 1.0:
        raise ValueError("loss_weight_max must be at least 1.0 so the base weight stays valid.")
    if not 0.0 < config.loss_weight_scale_quantile <= 1.0:
        raise ValueError("loss_weight_scale_quantile must be in (0, 1].")
    if not 0.0 < config.huber_delta_quantile <= 1.0:
        raise ValueError("huber_delta_quantile must be in (0, 1].")
    if len(config.piecewise_weight_quantiles) != 3:
        raise ValueError("piecewise_weight_quantiles must contain exactly three quantiles.")
    if len(config.piecewise_weight_values) != 4:
        raise ValueError("piecewise_weight_values must contain exactly four weights.")

    quantiles = tuple(float(value) for value in config.piecewise_weight_quantiles)
    if sorted(quantiles) != list(quantiles):
        raise ValueError("piecewise_weight_quantiles must be sorted in increasing order.")
    if quantiles[0] <= 0.0 or quantiles[-1] >= 1.0:
        raise ValueError("piecewise_weight_quantiles must stay strictly inside (0, 1).")

    weights = tuple(float(value) for value in config.piecewise_weight_values)
    if any(value <= 0.0 for value in weights):
        raise ValueError("piecewise_weight_values must all be positive.")
    if sorted(weights) != list(weights):
        raise ValueError("piecewise_weight_values should be non-decreasing.")


def prepare_loss_state(split: dict[str, np.ndarray], config: ExperimentConfig) -> dict[str, Any]:
    """
    Build per-sample weights and Huber deltas from the training split only.

    The returned tensors are later reused for training and validation so the
    weighting logic stays fixed after the train split is observed.
    """

    validate_loss_config(config)

    train_targets = np.asarray(split["train_y"], dtype=np.float32)
    val_targets = np.asarray(split["val_y"], dtype=np.float32)
    train_groups = _resolve_group_keys(split.get("train_dataset"), config.loss_weighting_scope, len(train_targets))
    val_groups = _resolve_group_keys(split.get("val_dataset"), config.loss_weighting_scope, len(val_targets))

    group_specs = _build_group_specs(train_targets=train_targets, group_keys=train_groups, config=config)
    train_weights, train_deltas = _apply_group_specs(
        targets=train_targets,
        group_keys=train_groups,
        config=config,
        group_specs=group_specs,
    )
    val_weights, val_deltas = _apply_group_specs(
        targets=val_targets,
        group_keys=val_groups,
        config=config,
        group_specs=group_specs,
    )

    train_weight_mean = float(train_weights.mean()) if len(train_weights) else 1.0
    normalization_factor = 1.0 / max(train_weight_mean, _EPSILON)
    train_weights = train_weights * normalization_factor
    val_weights = val_weights * normalization_factor

    summary = {
        "name": config.training_loss,
        "weighting_scope": config.loss_weighting_scope,
        "weight_alpha": float(config.loss_weight_alpha),
        "weight_max": float(config.loss_weight_max),
        "weight_scale_quantile": float(config.loss_weight_scale_quantile),
        "huber_delta_quantile": float(config.huber_delta_quantile),
        "piecewise_weight_quantiles": [float(value) for value in config.piecewise_weight_quantiles],
        "piecewise_weight_values": [float(value) for value in config.piecewise_weight_values],
        "train_weight_mean_before_normalization": train_weight_mean,
        "train_weight_mean_after_normalization": float(train_weights.mean()) if len(train_weights) else 1.0,
        "train_weight_min": float(train_weights.min()) if len(train_weights) else 1.0,
        "train_weight_max": float(train_weights.max()) if len(train_weights) else 1.0,
        "val_weight_min": float(val_weights.min()) if len(val_weights) else 1.0,
        "val_weight_max": float(val_weights.max()) if len(val_weights) else 1.0,
        "group_statistics": [
            {
                "group": group_name,
                "sample_count": int(group_spec["sample_count"]),
                "scale": float(group_spec["scale"]),
                "huber_delta": float(group_spec["huber_delta"]),
                "piecewise_edges": [float(value) for value in group_spec["piecewise_edges"]],
            }
            for group_name, group_spec in sorted(group_specs.items())
        ],
    }

    return {
        "train_weights": train_weights.astype(np.float32),
        "val_weights": val_weights.astype(np.float32),
        "train_deltas": train_deltas.astype(np.float32),
        "val_deltas": val_deltas.astype(np.float32),
        "summary": summary,
    }


def compute_training_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    sample_deltas: torch.Tensor,
    loss_name: str,
) -> torch.Tensor:
    """Compute one of the supported weighted training objectives."""

    errors = predictions - targets
    abs_errors = errors.abs()

    if loss_name in {"mae", "weighted_mae", "piecewise_weighted_mae"}:
        per_sample_loss = abs_errors
    elif loss_name == "weighted_huber":
        deltas = torch.clamp(sample_deltas, min=_EPSILON)
        quadratic = 0.5 * errors.pow(2)
        linear = deltas * (abs_errors - 0.5 * deltas)
        per_sample_loss = torch.where(abs_errors <= deltas, quadratic, linear)
    else:
        raise ValueError(f"Unsupported loss_name={loss_name!r}.")

    normalized_weights = sample_weights / torch.clamp(sample_weights.sum(), min=_EPSILON)
    return torch.sum(normalized_weights * per_sample_loss)


def _resolve_group_keys(
    dataset_ids: np.ndarray | None,
    weighting_scope: str,
    length: int,
) -> np.ndarray:
    if weighting_scope == "global" or dataset_ids is None:
        return np.repeat("__global__", length).astype(object)

    labels = np.asarray(dataset_ids, dtype=object)
    if len(labels) != length:
        raise ValueError("Dataset IDs must line up with the target array for loss weighting.")

    group_keys = []
    for label in labels:
        label_text = str(label)
        ticker = label_text.split("_")[0].strip().upper()
        group_keys.append(ticker or "__global__")
    return np.asarray(group_keys, dtype=object)


def _build_group_specs(
    train_targets: np.ndarray,
    group_keys: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, dict[str, Any]]:
    abs_targets = np.abs(np.asarray(train_targets, dtype=np.float32))
    if len(abs_targets) == 0:
        raise ValueError("Cannot prepare loss weights with an empty training split.")

    global_scale = _safe_quantile(abs_targets, config.loss_weight_scale_quantile)
    global_huber_delta = _safe_quantile(abs_targets, config.huber_delta_quantile)
    global_piecewise_edges = _safe_quantiles(abs_targets, config.piecewise_weight_quantiles)
    fallback = {
        "sample_count": int(len(abs_targets)),
        "scale": global_scale,
        "huber_delta": global_huber_delta,
        "piecewise_edges": global_piecewise_edges,
    }

    group_specs: dict[str, dict[str, Any]] = {}
    for group_name in np.unique(group_keys):
        mask = group_keys == group_name
        group_abs = abs_targets[mask]
        if len(group_abs) == 0:
            group_specs[str(group_name)] = dict(fallback)
            continue
        group_specs[str(group_name)] = {
            "sample_count": int(len(group_abs)),
            "scale": _safe_quantile(group_abs, config.loss_weight_scale_quantile),
            "huber_delta": _safe_quantile(group_abs, config.huber_delta_quantile),
            "piecewise_edges": _safe_quantiles(group_abs, config.piecewise_weight_quantiles),
        }

    if "__global__" not in group_specs:
        group_specs["__global__"] = fallback
    return group_specs


def _apply_group_specs(
    targets: np.ndarray,
    group_keys: np.ndarray,
    config: ExperimentConfig,
    group_specs: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    abs_targets = np.abs(np.asarray(targets, dtype=np.float32))
    weights = np.ones(len(abs_targets), dtype=np.float32)
    deltas = np.ones(len(abs_targets), dtype=np.float32)
    fallback = group_specs["__global__"]

    for group_name in np.unique(group_keys):
        mask = group_keys == group_name
        if not np.any(mask):
            continue
        group_spec = group_specs.get(str(group_name), fallback)
        group_abs = abs_targets[mask]
        deltas[mask] = float(group_spec["huber_delta"])

        if config.training_loss == "piecewise_weighted_mae":
            weights[mask] = _piecewise_weights(
                values=group_abs,
                edges=group_spec["piecewise_edges"],
                weight_values=config.piecewise_weight_values,
            )
        elif config.training_loss in {"weighted_mae", "weighted_huber"}:
            weights[mask] = _relative_magnitude_weights(
                values=group_abs,
                scale=float(group_spec["scale"]),
                alpha=float(config.loss_weight_alpha),
                weight_max=float(config.loss_weight_max),
            )

    return weights, deltas


def _relative_magnitude_weights(
    values: np.ndarray,
    scale: float,
    alpha: float,
    weight_max: float,
) -> np.ndarray:
    scale = max(float(scale), _EPSILON)
    raw = 1.0 + alpha * (values / scale)
    return np.clip(raw, 1.0, weight_max).astype(np.float32)


def _piecewise_weights(
    values: np.ndarray,
    edges: Sequence[float],
    weight_values: Sequence[float],
) -> np.ndarray:
    bucket_index = np.digitize(values, np.asarray(edges, dtype=np.float32), right=False)
    bucket_weights = np.asarray(weight_values, dtype=np.float32)
    return bucket_weights[bucket_index]


def _safe_quantile(values: np.ndarray, quantile: float) -> float:
    if len(values) == 0:
        return 1.0
    return max(float(np.quantile(values, quantile)), _EPSILON)


def _safe_quantiles(values: np.ndarray, quantiles: Sequence[float]) -> list[float]:
    if len(values) == 0:
        return [1.0 for _ in quantiles]
    raw = np.quantile(values, quantiles).astype(np.float32)
    clipped = np.maximum(raw, _EPSILON)
    monotonic = np.maximum.accumulate(clipped)
    return monotonic.tolist()
