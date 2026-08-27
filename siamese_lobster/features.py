from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ofi(lob_df: pd.DataFrame, n_levels: int = 10) -> pd.DataFrame:
    """
    Compute ask-side and bid-side order flow imbalance features.

    The first tick has no previous book state to compare against, so we keep one
    leading NaN row. That preserves one-to-one alignment with the raw LOB rows,
    which matters once we stay in event time and allow repeated timestamps.
    """

    if lob_df.empty:
        columns = [f"aOF{level}" for level in range(1, n_levels + 1)]
        columns.extend(f"bOF{level}" for level in range(1, n_levels + 1))
        return pd.DataFrame(index=lob_df.index, columns=columns, dtype=np.float32)

    ofi_rows: list[list[float]] = [[np.nan] * (2 * n_levels)]

    for i in range(1, len(lob_df)):
        curr = lob_df.iloc[i]
        prev = lob_df.iloc[i - 1]
        ask_flow: list[float] = []
        bid_flow: list[float] = []

        for level in range(1, n_levels + 1):
            b_curr, vb_curr = curr[f"bid{level}"], curr[f"vbid{level}"]
            b_prev, vb_prev = prev[f"bid{level}"], prev[f"vbid{level}"]
            a_curr, va_curr = curr[f"ask{level}"], curr[f"vask{level}"]
            a_prev, va_prev = prev[f"ask{level}"], prev[f"vask{level}"]

            # Bid OFI follows the same case split as the paper/notebook.
            if b_curr > b_prev:
                bid_flow.append(vb_curr)
            elif b_curr == b_prev:
                bid_flow.append(vb_curr - vb_prev)
            else:
                bid_flow.append(-vb_curr)

            # Ask OFI is the symmetric version on the sell side.
            if a_curr > a_prev:
                ask_flow.append(-va_curr)
            elif a_curr == a_prev:
                ask_flow.append(va_curr - va_prev)
            else:
                ask_flow.append(va_curr)

        ofi_rows.append(ask_flow + bid_flow)

    columns = [f"aOF{level}" for level in range(1, n_levels + 1)]
    columns.extend(f"bOF{level}" for level in range(1, n_levels + 1))
    return pd.DataFrame(ofi_rows, index=lob_df.index, columns=columns, dtype=np.float32)


def compute_mid_price(lob_df: pd.DataFrame) -> pd.Series:
    """Best-ask / best-bid midpoint used in the paper's target definition."""

    return (lob_df["ask1"] + lob_df["bid1"]) / 2.0


def compute_target(lob_df: pd.DataFrame, horizon: int = 10, clip_value: float = 1.0) -> pd.Series:
    """
    Predict the average future mid-price change over the next h ticks.

    This follows equation (5) from the paper. We also clip extreme values,
    matching the paper's discussion about capping abnormal large moves.
    """

    mid = compute_mid_price(lob_df)
    future_mid = pd.concat([mid.shift(-step) for step in range(1, horizon + 1)], axis=1).mean(axis=1, skipna=False)
    target = future_mid - mid
    if clip_value is not None:
        target = target.clip(lower=-clip_value, upper=clip_value)
    return target


def _build_lob_feature_frame(
    lob_df: pd.DataFrame,
    n_levels: int = 10,
    log_volume_inputs: bool = False,
) -> tuple[pd.DataFrame, float]:
    """
    Split raw LOB into ask-side and bid-side features for the Siamese model.

    We center prices by the first observed mid-price of the day because the paper
    centers by the previous close, which is not available in this one-day sample.
    """

    ask_cols: list[str] = []
    bid_cols: list[str] = []
    for level in range(1, n_levels + 1):
        ask_cols.extend([f"ask{level}", f"vask{level}"])
        bid_cols.extend([f"bid{level}", f"vbid{level}"])

    centered = lob_df.copy()
    reference_mid = float(compute_mid_price(centered).iloc[0])

    price_cols = [col for col in centered.columns if not col.startswith("v")]
    centered[price_cols] = centered[price_cols] - reference_mid

    if log_volume_inputs:
        volume_cols = [col for col in centered.columns if col.startswith("v")]
        centered[volume_cols] = np.log1p(centered[volume_cols])

    return centered[ask_cols + bid_cols], reference_mid


def build_feature_matrix(
    lob_df: pd.DataFrame,
    feature_set: str,
    n_levels: int,
    log_volume_inputs: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return either raw LOB features or OFI features in Siamese-ready layout."""

    if feature_set == "lob":
        features, reference_mid = _build_lob_feature_frame(
            lob_df,
            n_levels=n_levels,
            log_volume_inputs=log_volume_inputs,
        )
        return features, {"reference_mid": reference_mid}

    if feature_set == "ofi":
        return compute_ofi(lob_df, n_levels=n_levels), {}

    raise ValueError(f"Unsupported feature_set={feature_set!r}")
