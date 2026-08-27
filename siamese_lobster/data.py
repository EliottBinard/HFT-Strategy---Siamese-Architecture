from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


MESSAGE_COLUMNS = ["time", "type", "order_id", "size", "price", "direction"]
ALLOWED_EVENT_SAMPLING_RULES = {"all_ticks", "price_move"}
ALLOWED_PRICE_MOVE_THRESHOLD_MODES = {"absolute", "spread_multiple", "mid_bps"}
LOBSTER_ORDERBOOK_RE = re.compile(
    r"^(?P<ticker>[A-Z]+)_(?P<trading_date>\d{4}-\d{2}-\d{2})_"
    r"(?P<start_time>\d+)_(?P<end_time>\d+)_orderbook_(?P<n_levels>\d+)\.csv$"
)
LOBSTER_MESSAGE_RE = re.compile(
    r"^(?P<ticker>[A-Z]+)_(?P<trading_date>\d{4}-\d{2}-\d{2})_"
    r"(?P<start_time>\d+)_(?P<end_time>\d+)_message_(?P<n_levels>\d+)\.csv$"
)


@dataclass(frozen=True)
class LobsterFilePair:
    """One orderbook/message file pair for a ticker/day sample."""

    ticker: str
    trading_date: str
    start_time: str
    end_time: str
    n_levels: int
    orderbook_path: str
    message_path: str

    @property
    def label(self) -> str:
        return f"{self.ticker}_{self.trading_date}_{self.start_time}_{self.end_time}_L{self.n_levels}"


def _parse_lobster_filename(path: str | Path, file_kind: str) -> dict[str, str | int]:
    path = Path(path)
    pattern = LOBSTER_ORDERBOOK_RE if file_kind == "orderbook" else LOBSTER_MESSAGE_RE
    match = pattern.match(path.name)
    if match is None:
        raise ValueError(
            f"Expected a LOBSTER {file_kind} filename such as "
            f"'AAPL_2012-06-21_34200000_57600000_{file_kind}_10.csv', got {path.name!r}."
        )

    parsed = match.groupdict()
    parsed["n_levels"] = int(parsed["n_levels"])
    return parsed


def build_lobster_file_pair(
    orderbook_path: str | Path,
    message_path: str | Path,
    expected_n_levels: int | None = None,
) -> LobsterFilePair:
    """Validate one explicit orderbook/message pair and return structured metadata."""

    orderbook_info = _parse_lobster_filename(orderbook_path, file_kind="orderbook")
    message_info = _parse_lobster_filename(message_path, file_kind="message")

    for key in ("ticker", "trading_date", "start_time", "end_time", "n_levels"):
        if orderbook_info[key] != message_info[key]:
            raise ValueError(
                "Orderbook and message filenames must describe the same ticker/day sample. "
                f"Mismatch on {key!r}: {orderbook_info[key]!r} != {message_info[key]!r}."
            )

    if expected_n_levels is not None and orderbook_info["n_levels"] != expected_n_levels:
        raise ValueError(
            f"Expected n_levels={expected_n_levels}, found {orderbook_info['n_levels']} in {Path(orderbook_path).name}."
        )

    return LobsterFilePair(
        ticker=str(orderbook_info["ticker"]),
        trading_date=str(orderbook_info["trading_date"]),
        start_time=str(orderbook_info["start_time"]),
        end_time=str(orderbook_info["end_time"]),
        n_levels=int(orderbook_info["n_levels"]),
        orderbook_path=str(Path(orderbook_path)),
        message_path=str(Path(message_path)),
    )


def discover_lobster_pairs(
    data_dir: str | Path,
    tickers: tuple[str, ...] | None = None,
    n_levels: int = 10,
) -> list[LobsterFilePair]:
    """Discover all matching LOBSTER orderbook/message pairs inside one directory."""

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    ticker_filter = {ticker.upper() for ticker in tickers} if tickers else None
    pairs: list[LobsterFilePair] = []

    for orderbook_path in sorted(data_dir.glob("*_orderbook_*.csv")):
        try:
            orderbook_info = _parse_lobster_filename(orderbook_path, file_kind="orderbook")
        except ValueError:
            continue

        if orderbook_info["n_levels"] != n_levels:
            continue

        ticker = str(orderbook_info["ticker"])
        if ticker_filter is not None and ticker not in ticker_filter:
            continue

        message_name = (
            f"{ticker}_{orderbook_info['trading_date']}_{orderbook_info['start_time']}_"
            f"{orderbook_info['end_time']}_message_{orderbook_info['n_levels']}.csv"
        )
        message_path = data_dir / message_name
        if not message_path.exists():
            raise FileNotFoundError(f"Missing message file for {orderbook_path.name}: expected {message_name}")

        pairs.append(
            build_lobster_file_pair(
                orderbook_path=orderbook_path,
                message_path=message_path,
                expected_n_levels=n_levels,
            )
        )

    if not pairs:
        ticker_text = ", ".join(sorted(ticker_filter)) if ticker_filter else "all tickers"
        raise ValueError(f"No LOBSTER orderbook/message pairs found in {data_dir} for {ticker_text}.")

    return pairs


def resolve_lobster_file_pairs(
    orderbook_path: str | None,
    message_path: str | None,
    data_dir: str | None,
    tickers: tuple[str, ...] | None,
    n_levels: int,
) -> list[LobsterFilePair]:
    """Resolve either one explicit pair or every matching pair inside a data directory."""

    if data_dir is not None:
        if orderbook_path is not None or message_path is not None:
            raise ValueError("Pass either --data-dir or --orderbook-path/--message-path, not both.")
        return discover_lobster_pairs(data_dir=data_dir, tickers=tickers, n_levels=n_levels)

    if orderbook_path is None or message_path is None:
        raise ValueError(
            "Provide either --data-dir for multi-ticker training or both --orderbook-path and --message-path."
        )

    return [
        build_lobster_file_pair(
            orderbook_path=orderbook_path,
            message_path=message_path,
            expected_n_levels=n_levels,
        )
    ]


def load_lobster(
    orderbook_path: str,
    message_path: str,
    n_levels: int = 10,
    market_open: str = "09:30:00",
    market_close: str = "16:00:00",
    resample_freq: str | None = None,
) -> pd.DataFrame:
    """
    Load one LOBSTER orderbook/message pair.

    By default we preserve the original event-time ticks so `window_size` and
    `horizon` continue to mean "ticks" in the paper's sense. Optional resampling
    is still available for exploratory variants.

    The output keeps the usual LOB column ordering:
    ask1, vask1, bid1, vbid1, ... ask10, vask10, bid10, vbid10.
    """

    messages = pd.read_csv(message_path, header=None, names=MESSAGE_COLUMNS)

    orderbook_columns: list[str] = []
    for level in range(1, n_levels + 1):
        orderbook_columns.extend([f"ask{level}", f"vask{level}", f"bid{level}", f"vbid{level}"])

    orderbook = pd.read_csv(orderbook_path, header=None, names=orderbook_columns)

    # LOBSTER stores prices as integers with four implied decimal places.
    price_columns = [column for column in orderbook_columns if not column.startswith("v")]
    orderbook[price_columns] = orderbook[price_columns] / 10000.0

    date_str = Path(orderbook_path).name.split("_")[1]
    orderbook["timestamp"] = pd.to_datetime(date_str) + pd.to_timedelta(messages["time"], unit="s")
    orderbook = orderbook.set_index("timestamp").sort_index()

    open_dt = pd.Timestamp(f"{date_str} {market_open}")
    close_dt = pd.Timestamp(f"{date_str} {market_close}")
    intraday = orderbook[(orderbook.index >= open_dt) & (orderbook.index <= close_dt)]

    if resample_freq is None:
        return intraday

    return intraday.resample(resample_freq).last().dropna()


def validate_event_sampling_config(
    event_sampling_rule: str,
    price_move_threshold: float | None = None,
    price_move_threshold_mode: str = "absolute",
) -> None:
    """Validate the additive event-sampling options before training starts."""

    if event_sampling_rule not in ALLOWED_EVENT_SAMPLING_RULES:
        raise ValueError(
            f"Unsupported event_sampling_rule={event_sampling_rule!r}. "
            f"Allowed values are {sorted(ALLOWED_EVENT_SAMPLING_RULES)}."
        )

    if price_move_threshold_mode not in ALLOWED_PRICE_MOVE_THRESHOLD_MODES:
        raise ValueError(
            f"Unsupported price_move_threshold_mode={price_move_threshold_mode!r}. "
            f"Allowed values are {sorted(ALLOWED_PRICE_MOVE_THRESHOLD_MODES)}."
        )

    if event_sampling_rule == "price_move":
        if price_move_threshold is None:
            raise ValueError("price_move_threshold must be provided when event_sampling_rule='price_move'.")
        if price_move_threshold <= 0:
            raise ValueError("price_move_threshold must be strictly positive.")


def describe_sampling_mode(
    resample_freq: str | None,
    event_sampling_rule: str = "all_ticks",
    price_move_threshold: float | None = None,
    price_move_threshold_mode: str = "absolute",
    keep_last_sampled_event: bool = False,
) -> str:
    """Return a compact text description of the current sampling pipeline."""

    base_mode = "event" if resample_freq is None else f"resample:{resample_freq}"
    if event_sampling_rule == "all_ticks":
        return base_mode

    threshold_text = "unset" if price_move_threshold is None else f"{price_move_threshold:g}"
    suffix = ":keep_last" if keep_last_sampled_event else ""
    return f"{base_mode}|{event_sampling_rule}:{price_move_threshold_mode}:{threshold_text}{suffix}"


def build_price_move_event_mask(
    lob_df: pd.DataFrame,
    price_move_threshold: float,
    price_move_threshold_mode: str = "absolute",
    keep_last_sampled_event: bool = False,
) -> np.ndarray:
    """
    Keep the first event, then only keep later events once mid-price has moved
    enough from the previously kept event.

    This creates an intrinsic-event clock that is still chronological, but no
    longer updates on every raw book event.
    """

    validate_event_sampling_config(
        event_sampling_rule="price_move",
        price_move_threshold=price_move_threshold,
        price_move_threshold_mode=price_move_threshold_mode,
    )

    row_count = len(lob_df)
    if row_count == 0:
        return np.zeros(0, dtype=bool)
    if row_count == 1:
        return np.ones(1, dtype=bool)

    ask = lob_df["ask1"].to_numpy(dtype=np.float64)
    bid = lob_df["bid1"].to_numpy(dtype=np.float64)
    mid = (ask + bid) / 2.0

    if price_move_threshold_mode == "absolute":
        thresholds = np.full(row_count, float(price_move_threshold), dtype=np.float64)
    elif price_move_threshold_mode == "spread_multiple":
        spread = np.maximum(ask - bid, 1e-12)
        thresholds = spread * float(price_move_threshold)
    elif price_move_threshold_mode == "mid_bps":
        thresholds = np.maximum(np.abs(mid), 1e-12) * (float(price_move_threshold) / 10_000.0)
    else:
        raise ValueError(
            f"Unsupported price_move_threshold_mode={price_move_threshold_mode!r}. "
            f"Allowed values are {sorted(ALLOWED_PRICE_MOVE_THRESHOLD_MODES)}."
        )

    keep_mask = np.zeros(row_count, dtype=bool)
    keep_mask[0] = True
    last_kept_mid = mid[0]

    for idx in range(1, row_count):
        if abs(mid[idx] - last_kept_mid) >= thresholds[idx]:
            keep_mask[idx] = True
            last_kept_mid = mid[idx]

    if keep_last_sampled_event:
        keep_mask[-1] = True

    return keep_mask


def _timedelta_statistics(index: pd.Index, step_count: int) -> dict[str, float | int | None]:
    """Summarize the clock time between points separated by a fixed number of steps."""

    timestamps = pd.DatetimeIndex(index)
    if step_count <= 0:
        raise ValueError("step_count must be positive.")
    if len(timestamps) <= step_count:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p90_ms": None,
            "min_ms": None,
            "max_ms": None,
        }

    deltas_ms = (timestamps.asi8[step_count:] - timestamps.asi8[:-step_count]) / 1_000_000.0
    return {
        "count": int(len(deltas_ms)),
        "mean_ms": float(np.mean(deltas_ms)),
        "median_ms": float(np.median(deltas_ms)),
        "p90_ms": float(np.quantile(deltas_ms, 0.9)),
        "min_ms": float(np.min(deltas_ms)),
        "max_ms": float(np.max(deltas_ms)),
    }


def summarize_event_sampling(
    original_lob: pd.DataFrame,
    sampled_lob: pd.DataFrame,
    event_sampling_rule: str,
    price_move_threshold: float | None = None,
    price_move_threshold_mode: str = "absolute",
    keep_last_sampled_event: bool = False,
    horizons: tuple[int, ...] = (10, 20, 50),
    lookback_window: int = 50,
) -> dict[str, object]:
    """Return clock-time and retention summaries for one sampling rule."""

    rows_before = int(len(original_lob))
    rows_after = int(len(sampled_lob))
    retained_fraction = float(rows_after / rows_before) if rows_before else 0.0
    lookback_step_count = max(int(lookback_window) - 1, 1)

    horizon_span_ms = {
        str(int(horizon)): _timedelta_statistics(sampled_lob.index, step_count=int(horizon))
        for horizon in horizons
    }

    return {
        "event_sampling_rule": event_sampling_rule,
        "price_move_threshold": None if price_move_threshold is None else float(price_move_threshold),
        "price_move_threshold_mode": price_move_threshold_mode if event_sampling_rule == "price_move" else None,
        "keep_last_sampled_event": bool(keep_last_sampled_event),
        "rows_before_sampling": rows_before,
        "rows_after_sampling": rows_after,
        "retained_fraction": retained_fraction,
        "sampled_event_gap_ms": _timedelta_statistics(sampled_lob.index, step_count=1),
        "lookback_window_size": int(lookback_window),
        "lookback_step_count": int(lookback_step_count),
        "lookback_window_span_ms": _timedelta_statistics(sampled_lob.index, step_count=lookback_step_count),
        "horizon_span_ms": horizon_span_ms,
    }


def apply_event_sampling_rule(
    lob_df: pd.DataFrame,
    event_sampling_rule: str = "all_ticks",
    price_move_threshold: float | None = None,
    price_move_threshold_mode: str = "absolute",
    keep_last_sampled_event: bool = False,
    horizons: tuple[int, ...] = (10, 20, 50),
    lookback_window: int = 50,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply one additive event-sampling rule and return the filtered sequence plus summary metadata."""

    validate_event_sampling_config(
        event_sampling_rule=event_sampling_rule,
        price_move_threshold=price_move_threshold,
        price_move_threshold_mode=price_move_threshold_mode,
    )

    if event_sampling_rule == "all_ticks":
        sampled_lob = lob_df
    elif event_sampling_rule == "price_move":
        keep_mask = build_price_move_event_mask(
            lob_df,
            price_move_threshold=float(price_move_threshold),
            price_move_threshold_mode=price_move_threshold_mode,
            keep_last_sampled_event=keep_last_sampled_event,
        )
        sampled_lob = lob_df.iloc[keep_mask]
    else:
        raise ValueError(
            f"Unsupported event_sampling_rule={event_sampling_rule!r}. "
            f"Allowed values are {sorted(ALLOWED_EVENT_SAMPLING_RULES)}."
        )

    sampled_lob = sampled_lob.copy()
    summary = summarize_event_sampling(
        original_lob=lob_df,
        sampled_lob=sampled_lob,
        event_sampling_rule=event_sampling_rule,
        price_move_threshold=price_move_threshold,
        price_move_threshold_mode=price_move_threshold_mode,
        keep_last_sampled_event=keep_last_sampled_event,
        horizons=horizons,
        lookback_window=lookback_window,
    )
    return sampled_lob, summary


def _rolling_window_view(values: np.ndarray, window_size: int) -> np.ndarray:
    """Create an overlapping rolling-window view without materializing copies."""

    sample_count = len(values) - window_size + 1
    if sample_count <= 0:
        raise ValueError("Not enough rows to create the requested rolling window dataset.")

    stride_time, stride_feature = values.strides
    return np.lib.stride_tricks.as_strided(
        values,
        shape=(sample_count, window_size, values.shape[1]),
        strides=(stride_time, stride_time, stride_feature),
        writeable=True,
    )


def build_windows(
    feature_frame: pd.DataFrame,
    target: pd.Series,
    window_size: int,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Turn sequential LOB features into rolling windows of shape:
    samples x lookback x features.
    """

    if len(feature_frame) != len(target):
        raise ValueError(
            "feature_frame and target must have the same number of rows. "
            "Derived features such as OFI should preserve row-wise alignment "
            "with the raw LOB sequence."
        )

    feature_values = np.asarray(feature_frame.to_numpy(dtype=np.float32), order="C")
    target_values = target.to_numpy(dtype=np.float32)
    timestamps = feature_frame.index.to_numpy()
    windows = _rolling_window_view(feature_values, window_size=window_size)

    labels = target_values[window_size - 1 :]
    label_timestamps = timestamps[window_size - 1 :]

    # Drop windows with unavailable future targets or missing derived-feature rows.
    feature_window_valid = ~np.isnan(windows).any(axis=(1, 2))
    label_valid = ~np.isnan(labels)
    valid_rows = feature_window_valid & label_valid

    valid_indices = np.flatnonzero(valid_rows)
    if len(valid_indices) == 0:
        raise ValueError("No valid rolling windows remain after dropping NaN features/targets.")

    if valid_indices[-1] - valid_indices[0] + 1 == len(valid_indices):
        start = int(valid_indices[0])
        stop = int(valid_indices[-1]) + 1
        windows = windows[start:stop]
        labels = labels[start:stop]
        label_timestamps = label_timestamps[start:stop]
    else:
        windows = windows[valid_rows].copy()
        labels = labels[valid_rows]
        label_timestamps = label_timestamps[valid_rows]

    if max_samples is not None and max_samples < len(windows):
        windows = windows[:max_samples]
        labels = labels[:max_samples]
        label_timestamps = label_timestamps[:max_samples]

    return windows, labels.astype(np.float32), label_timestamps


def chronological_split(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    train_fraction: float,
    val_fraction: float,
) -> dict[str, np.ndarray]:
    """Split sequential data without shuffling so validation/test remain future data."""

    total = len(x)
    train_end = int(total * train_fraction)
    val_end = train_end + int(total * val_fraction)

    if train_end <= 0 or val_end <= train_end or val_end >= total:
        raise ValueError("Invalid train/validation split for the available number of samples.")

    return {
        "train_x": x[:train_end],
        "train_y": y[:train_end],
        "train_ts": timestamps[:train_end],
        "val_x": x[train_end:val_end],
        "val_y": y[train_end:val_end],
        "val_ts": timestamps[train_end:val_end],
        "test_x": x[val_end:],
        "test_y": y[val_end:],
        "test_ts": timestamps[val_end:],
    }


def chronological_holdout_index_ranges(
    total: int,
    val_count: int,
    test_count: int,
    embargo_steps: int = 0,
    min_train_count: int = 1,
) -> dict[str, int]:
    """Build one train/validation/test split with optional embargo gaps before val and test."""

    if total <= 0:
        raise ValueError("total must be positive.")
    if val_count <= 0 or test_count <= 0:
        raise ValueError("val_count and test_count must be positive.")
    if embargo_steps < 0:
        raise ValueError("embargo_steps cannot be negative.")
    if min_train_count <= 0:
        raise ValueError("min_train_count must be positive.")

    test_end = total
    test_start = test_end - test_count
    val_end = test_start - embargo_steps
    val_start = val_end - val_count
    train_end = val_start - embargo_steps

    if train_end < min_train_count:
        raise ValueError(
            "Not enough samples to create a chronological holdout split with the requested "
            f"val_count={val_count}, test_count={test_count}, embargo_steps={embargo_steps}, "
            f"min_train_count={min_train_count}."
        )

    return {
        "train_start": 0,
        "train_end": int(train_end),
        "val_start": int(val_start),
        "val_end": int(val_end),
        "test_start": int(test_start),
        "test_end": int(test_end),
    }


def chronological_cv_index_ranges(
    total: int,
    val_count: int,
    test_count: int,
    num_folds: int = 3,
    embargo_steps: int = 0,
    min_train_count: int | None = None,
) -> list[dict[str, int]]:
    """
    Create expanding-window chronological validation folds while keeping the final
    test block untouched for later evaluation.
    """

    if total <= 0:
        raise ValueError("total must be positive.")
    if val_count <= 0 or test_count <= 0:
        raise ValueError("val_count and test_count must be positive.")
    if num_folds <= 0:
        raise ValueError("num_folds must be positive.")
    if embargo_steps < 0:
        raise ValueError("embargo_steps cannot be negative.")

    test_start = total - test_count
    latest_val_end = test_start - embargo_steps
    latest_val_start = latest_val_end - val_count
    if latest_val_start <= 0:
        raise ValueError("Not enough samples remain before the final test block to build validation folds.")

    if min_train_count is None:
        min_train_count = max(val_count, embargo_steps + 1)
    if min_train_count <= 0:
        raise ValueError("min_train_count must be positive.")

    earliest_val_start = min_train_count + embargo_steps
    if earliest_val_start > latest_val_start:
        raise ValueError(
            "Not enough samples to create the requested number of chronological CV folds with the chosen embargo."
        )

    val_starts = np.linspace(earliest_val_start, latest_val_start, num=num_folds, dtype=int)
    val_starts = np.unique(val_starts)
    folds: list[dict[str, int]] = []

    for fold_index, val_start in enumerate(val_starts):
        val_end = int(val_start + val_count)
        train_end = int(val_start - embargo_steps)
        if train_end < min_train_count:
            continue
        folds.append(
            {
                "fold_index": int(fold_index),
                "train_start": 0,
                "train_end": int(train_end),
                "val_start": int(val_start),
                "val_end": int(val_end),
                "test_start": int(test_start),
                "test_end": int(total),
            }
        )

    if not folds:
        raise ValueError("No valid chronological CV folds were created.")

    return folds


def _equal_period_boundaries(total: int, period_count: int) -> np.ndarray:
    """Split a sequence into approximately equal contiguous periods."""

    if period_count <= 0:
        raise ValueError("period_count must be positive.")
    if total < period_count:
        raise ValueError(
            f"Cannot split {total} samples into {period_count} non-empty periods. "
            "Use fewer periods or more data."
        )

    boundaries = np.linspace(0, total, period_count + 1, dtype=int)
    widths = np.diff(boundaries)
    if np.any(widths <= 0):
        raise ValueError("Every rolling period must contain at least one sample.")
    return boundaries


def rolling_period_index_ranges(
    total: int,
    period_count: int,
    train_periods: int = 5,
    val_periods: int = 1,
    test_periods: int = 1,
    step: int = 1,
    num_folds: int | None = 10,
) -> list[dict[str, int | tuple[int, int]]]:
    """Return only the index ranges for each rolling fold, without slicing arrays yet."""

    total_period_window = val_periods + train_periods + test_periods
    if total_period_window > period_count:
        raise ValueError(
            "The requested rolling split needs more periods than are available. "
            f"Need {total_period_window}, received {period_count}."
        )
    if step <= 0:
        raise ValueError("rolling step must be positive.")

    boundaries = _equal_period_boundaries(total, period_count=period_count)
    max_possible_folds = 1 + (period_count - total_period_window) // step
    fold_count = max_possible_folds if num_folds is None else min(int(num_folds), max_possible_folds)

    ranges: list[dict[str, int | tuple[int, int]]] = []
    for fold_index in range(fold_count):
        val_period_start = fold_index * step
        train_period_start = val_period_start + val_periods
        test_period_start = train_period_start + train_periods

        val_start = int(boundaries[val_period_start])
        val_end = int(boundaries[val_period_start + val_periods])
        train_start = int(boundaries[train_period_start])
        train_end = int(boundaries[train_period_start + train_periods])
        test_start = int(boundaries[test_period_start])
        test_end = int(boundaries[test_period_start + test_periods])

        ranges.append(
            {
                "fold_index": fold_index,
                "period_count": period_count,
                "train_start": train_start,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
                "test_start": test_start,
                "test_end": test_end,
                "val_period_range": (val_period_start, val_period_start + val_periods - 1),
                "train_period_range": (train_period_start, train_period_start + train_periods - 1),
                "test_period_range": (test_period_start, test_period_start + test_periods - 1),
            }
        )

    if not ranges:
        raise ValueError("The rolling split produced no folds.")

    return ranges


def rolling_period_splits(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    period_count: int,
    train_periods: int = 5,
    val_periods: int = 1,
    test_periods: int = 1,
    step: int = 1,
    num_folds: int | None = 10,
) -> list[dict[str, np.ndarray | int | tuple[int, int]]]:
    """
    Build rolling validation/train/test splits that mirror the paper's procedure.

    We divide the chronological sequence into contiguous periods, then for each
    fold use:
    - validation: current period(s)
    - training: the next train_periods
    - testing: the period(s) after training

    This preserves temporal ordering and approximates the paper's rolling-window
    evaluation when only a limited amount of continuous data is available.
    """

    index_ranges = rolling_period_index_ranges(
        total=len(x),
        period_count=period_count,
        train_periods=train_periods,
        val_periods=val_periods,
        test_periods=test_periods,
        step=step,
        num_folds=num_folds,
    )

    splits: list[dict[str, np.ndarray | int | tuple[int, int]]] = []
    for fold_ranges in index_ranges:
        train_start = int(fold_ranges["train_start"])
        train_end = int(fold_ranges["train_end"])
        val_start = int(fold_ranges["val_start"])
        val_end = int(fold_ranges["val_end"])
        test_start = int(fold_ranges["test_start"])
        test_end = int(fold_ranges["test_end"])

        splits.append(
            {
                "fold_index": int(fold_ranges["fold_index"]),
                "train_x": x[train_start:train_end],
                "train_y": y[train_start:train_end],
                "train_ts": timestamps[train_start:train_end],
                "val_x": x[val_start:val_end],
                "val_y": y[val_start:val_end],
                "val_ts": timestamps[val_start:val_end],
                "test_x": x[test_start:test_end],
                "test_y": y[test_start:test_end],
                "test_ts": timestamps[test_start:test_end],
                "period_count": int(fold_ranges["period_count"]),
                "val_period_range": fold_ranges["val_period_range"],
                "train_period_range": fold_ranges["train_period_range"],
                "test_period_range": fold_ranges["test_period_range"],
            }
        )

    return splits


def standardize_features(split: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Fit feature normalization on the training slice only and apply it everywhere.

    This avoids leaking future information into validation or test data.
    """

    mean = split["train_x"].mean(axis=(0, 1), keepdims=True)
    std = split["train_x"].std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    normalized: dict[str, np.ndarray] = {}
    for key, value in split.items():
        if key.endswith("_x"):
            normalized[key] = ((value - mean) / std).astype(np.float32)
        else:
            normalized[key] = value

    return normalized, mean.astype(np.float32), std.astype(np.float32)
