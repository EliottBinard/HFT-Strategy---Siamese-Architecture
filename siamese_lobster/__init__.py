"""Utilities for reproducing the paper's Siamese CNN-LSTM on LOBSTER data."""

from .config import ExperimentConfig
from .data import (
    LobsterFilePair,
    apply_event_sampling_rule,
    build_lobster_file_pair,
    build_price_move_event_mask,
    build_windows,
    chronological_split,
    describe_sampling_mode,
    discover_lobster_pairs,
    load_lobster,
    rolling_period_index_ranges,
    rolling_period_splits,
    resolve_lobster_file_pairs,
    standardize_features,
    summarize_event_sampling,
    validate_event_sampling_config,
)
from .features import build_feature_matrix, compute_mid_price, compute_ofi, compute_target
from .ic_analysis import (
    add_signal_quantiles,
    build_signal_frame,
    compute_bucketed_ic,
    compute_grouped_ic_summary,
    compute_grouped_long_short_summary,
    compute_ic,
    compute_ic_summary,
    compute_long_short_summary,
    compute_long_short_table,
    compute_quantile_return_table,
    compute_top_bottom_spread,
    load_signal_frame,
)
from .model import SiameseCNNLSTM
from .train import evaluate_model, predict_model, train_model
from .utils import seed_everything
from .weight_analysis import (
    add_amplitude_buckets,
    build_target_weight_frame,
    compare_piecewise_weight_schedules,
    compute_weight_group_specs,
    preview_piecewise_weighting,
    preview_relative_weighting,
    summarize_weight_preview,
)

_EXPERIMENT_EXPORTS = {
    "build_model",
    "load_training_artifact",
    "prepare_paper_rolling_experiment_data",
    "prepare_experiment_data",
    "restore_model_from_artifact",
    "run_candidate_training_job",
    "run_horizon_sweep",
    "run_hyperparameter_grid_search",
    "run_experiment",
    "run_paper_rolling_training_job",
    "run_training_job",
    "save_training_artifact",
    "train_feature_search",
}

_TUNE_EXPORTS = {
    "compute_grouped_ic",
    "compute_split_ic_metrics",
    "run_bayesian_optimization",
}


def __getattr__(name: str):
    if name in _EXPERIMENT_EXPORTS:
        from . import experiment as experiment_module

        value = getattr(experiment_module, name)
        globals()[name] = value
        return value
    if name in _TUNE_EXPORTS:
        from . import tune as tune_module

        value = getattr(tune_module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ExperimentConfig",
    "LobsterFilePair",
    "SiameseCNNLSTM",
    "apply_event_sampling_rule",
    "build_model",
    "build_lobster_file_pair",
    "build_price_move_event_mask",
    "build_feature_matrix",
    "build_target_weight_frame",
    "build_windows",
    "chronological_split",
    "compute_mid_price",
    "compare_piecewise_weight_schedules",
    "compute_weight_group_specs",
    "compute_bucketed_ic",
    "compute_grouped_ic_summary",
    "compute_grouped_long_short_summary",
    "compute_ic",
    "compute_ic_summary",
    "compute_long_short_summary",
    "compute_long_short_table",
    "compute_ofi",
    "compute_quantile_return_table",
    "compute_top_bottom_spread",
    "compute_target",
    "describe_sampling_mode",
    "discover_lobster_pairs",
    "evaluate_model",
    "load_training_artifact",
    "load_signal_frame",
    "load_lobster",
    "predict_model",
    "preview_piecewise_weighting",
    "preview_relative_weighting",
    "prepare_paper_rolling_experiment_data",
    "prepare_experiment_data",
    "compute_grouped_ic",
    "compute_split_ic_metrics",
    "resolve_lobster_file_pairs",
    "restore_model_from_artifact",
    "rolling_period_index_ranges",
    "rolling_period_splits",
    "run_candidate_training_job",
    "run_horizon_sweep",
    "run_hyperparameter_grid_search",
    "run_experiment",
    "run_bayesian_optimization",
    "run_paper_rolling_training_job",
    "run_training_job",
    "save_training_artifact",
    "seed_everything",
    "standardize_features",
    "summarize_weight_preview",
    "summarize_event_sampling",
    "train_feature_search",
    "train_model",
    "validate_event_sampling_config",
    "add_amplitude_buckets",
    "add_signal_quantiles",
    "build_signal_frame",
]
