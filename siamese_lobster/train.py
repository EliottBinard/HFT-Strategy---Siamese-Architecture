from __future__ import annotations

from time import perf_counter
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .losses import compute_training_loss, prepare_loss_state


def _use_batch_progress(config: ExperimentConfig, show_progress: bool) -> bool:
    return show_progress and getattr(config, "progress_mode", "epoch") == "batch"


def _emit_training_message(message: str, show_progress: bool, log_fn: Callable[[str], None] | None) -> None:
    if log_fn is not None:
        log_fn(message)
    elif show_progress:
        print(message)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    sample_weights: np.ndarray | None = None,
    sample_deltas: np.ndarray | None = None,
) -> DataLoader:
    """Create a TensorDataset/DataLoader pair from NumPy arrays plus optional loss tensors."""

    tensors = [torch.from_numpy(x), torch.from_numpy(y)]
    if sample_weights is not None:
        tensors.append(torch.from_numpy(sample_weights.astype(np.float32)))
    if sample_deltas is not None:
        tensors.append(torch.from_numpy(sample_deltas.astype(np.float32)))
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def predict_model(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int,
    device: torch.device,
    show_progress: bool = False,
    description: str = "Inference",
) -> np.ndarray:
    """Run batched inference and return predictions as a NumPy array."""

    loader = DataLoader(torch.from_numpy(x), batch_size=batch_size, shuffle=False)
    predictions: list[np.ndarray] = []
    iterator = loader

    model.eval()
    with torch.no_grad():
        if show_progress:
            iterator = tqdm(loader, desc=description, unit="batch", leave=False)
        for batch_x in iterator:
            batch_x = batch_x.to(device)
            predictions.append(model(batch_x).cpu().numpy())

    return np.concatenate(predictions)


def evaluate_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
    show_progress: bool = False,
    description: str = "Evaluation",
) -> dict[str, float]:
    """Compute MAE/MSE/R2 plus the out-of-sample benchmark-style ROS2 metric."""

    y_pred = predict_model(
        model=model,
        x=x,
        batch_size=batch_size,
        device=device,
        show_progress=show_progress,
        description=description,
    )
    mse = mean_squared_error(y, y_pred)
    benchmark = np.full_like(y, fill_value=float(y.mean()))
    benchmark_mse = mean_squared_error(y, benchmark)
    ros2 = 1.0 - (mse / benchmark_mse if benchmark_mse > 0 else 0.0)

    return {
        "mae": float(mean_absolute_error(y, y_pred)),
        "mse": float(mse),
        "r2": float(r2_score(y, y_pred)),
        "ros2": float(ros2),
    }


def train_model(
    model: nn.Module,
    split: dict[str, np.ndarray],
    config: ExperimentConfig,
    device: torch.device,
    show_progress: bool = True,
    loss_state: dict[str, object] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, float]]:
    """
    Train with Adam plus validation early stopping, using the configured loss.
    """

    if loss_state is None:
        loss_state = prepare_loss_state(split, config)
    use_batch_progress = _use_batch_progress(config, show_progress)

    train_loader = make_loader(
        split["train_x"],
        split["train_y"],
        batch_size=config.batch_size,
        shuffle=True,
        sample_weights=loss_state["train_weights"],
        sample_deltas=loss_state["train_deltas"],
    )
    val_loader = make_loader(
        split["val_x"],
        split["val_y"],
        batch_size=config.batch_size,
        shuffle=False,
        sample_weights=loss_state["val_weights"],
        sample_deltas=loss_state["val_deltas"],
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    patience = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.max_epochs + 1):
        epoch_start = perf_counter()
        model.train()
        train_losses: list[float] = []
        train_iterator = train_loader
        if use_batch_progress:
            train_iterator = tqdm(
                train_loader,
                desc=f"Epoch {epoch:02d}/{config.max_epochs:02d} train",
                unit="batch",
                leave=False,
            )
        for batch_x, batch_y, batch_weights, batch_deltas in train_iterator:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_weights = batch_weights.to(device)
            batch_deltas = batch_deltas.to(device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_x)
            loss = compute_training_loss(
                predictions=predictions,
                targets=batch_y,
                sample_weights=batch_weights,
                sample_deltas=batch_deltas,
                loss_name=config.training_loss,
            )
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            if use_batch_progress:
                train_iterator.set_postfix(train_loss=f"{np.mean(train_losses):.6f}")

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            val_iterator = val_loader
            if use_batch_progress:
                val_iterator = tqdm(
                    val_loader,
                    desc=f"Epoch {epoch:02d}/{config.max_epochs:02d} val",
                    unit="batch",
                    leave=False,
                )
            for batch_x, batch_y, batch_weights, batch_deltas in val_iterator:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                batch_weights = batch_weights.to(device)
                batch_deltas = batch_deltas.to(device)
                predictions = model(batch_x)
                val_losses.append(
                    compute_training_loss(
                        predictions=predictions,
                        targets=batch_y,
                        sample_weights=batch_weights,
                        sample_deltas=batch_deltas,
                        loss_name=config.training_loss,
                    ).item()
                )
                if use_batch_progress:
                    val_iterator.set_postfix(val_loss=f"{np.mean(val_losses):.6f}")

        epoch_train = float(np.mean(train_losses))
        epoch_val = float(np.mean(val_losses))
        epoch_seconds = perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "loss_name": config.training_loss,
                "train_loss": epoch_train,
                "val_loss": epoch_val,
                "train_mae": epoch_train,
                "val_mae": epoch_val,
                "epoch_seconds": epoch_seconds,
            }
        )

        if epoch_val < best_val - 1e-6:
            best_val = epoch_val
            patience = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_tag = "improved"
        else:
            patience += 1
            best_tag = "no_improve"
            if patience >= config.early_stopping_patience:
                _emit_training_message(
                    f"epoch={epoch:02d} train_loss={epoch_train:.6f} val_loss={epoch_val:.6f} "
                    f"loss={config.training_loss} "
                    f"time={epoch_seconds:.1f}s best_val={best_val:.6f} "
                    f"patience={patience}/{config.early_stopping_patience} status={best_tag}",
                    show_progress=show_progress,
                    log_fn=log_fn,
                )
                _emit_training_message(
                    f"Early stopping triggered at epoch {epoch}.",
                    show_progress=show_progress,
                    log_fn=log_fn,
                )
                break

        _emit_training_message(
            f"epoch={epoch:02d} train_loss={epoch_train:.6f} val_loss={epoch_val:.6f} "
            f"loss={config.training_loss} "
            f"time={epoch_seconds:.1f}s best_val={best_val:.6f} "
            f"patience={patience}/{config.early_stopping_patience} status={best_tag}",
            show_progress=show_progress,
            log_fn=log_fn,
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    return history
