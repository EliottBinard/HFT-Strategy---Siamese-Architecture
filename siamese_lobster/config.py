from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    """Top-level settings for one Siamese CNN-LSTM experiment run."""

    orderbook_path: str | None = None
    message_path: str | None = None
    data_dir: str | None = None
    tickers: tuple[str, ...] | None = None
    feature_set: str = "lob"
    n_levels: int = 10
    resample_freq: str | None = None
    event_sampling_rule: str = "all_ticks"
    price_move_threshold: float | None = None
    price_move_threshold_mode: str = "absolute"
    keep_last_sampled_event: bool = False
    window_size: int = 50
    horizon: int = 10
    target_clip: float = 1.0
    split_strategy: str = "chronological"
    rolling_period_count: int | None = None
    rolling_train_periods: int = 5
    rolling_val_periods: int = 1
    rolling_test_periods: int = 1
    rolling_step: int = 1
    rolling_num_folds: int = 10
    standardize_inputs: bool = False
    log_volume_inputs: bool = False
    progress_mode: str = "epoch"
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    batch_size: int = 256
    max_epochs: int = 25
    learning_rate: float = 1e-4
    weight_decay: float = 1e-3
    early_stopping_patience: int = 5
    training_loss: str = "mae"
    loss_weighting_scope: str = "ticker"
    loss_weight_alpha: float = 1.0
    loss_weight_max: float = 4.0
    loss_weight_scale_quantile: float = 0.75
    huber_delta_quantile: float = 0.75
    piecewise_weight_quantiles: tuple[float, float, float] = (0.5, 0.8, 0.95)
    piecewise_weight_values: tuple[float, float, float, float] = (1.0, 2.0, 3.0, 4.0)
    hidden_dim: int = 64
    inception_channels: int = 16
    dropout: float = 0.1
    max_samples: int | None = None
    seed: int = 7
    output_json: str | None = None
