from typing import Any

import pandas as pd


SUPPORTED_SCORE_TRANSFORMS = {
    "identity",
    "score_1_3_to_0_1",
    "score_1_5_to_0_1",
    "score_0_1_to_0_2",
    "minmax",
}


def transform_score_value(value: Any, transform: str) -> float:
    """
    Transform a single scalar score.
    """
    v = float(value)

    if transform == "identity":
        return v
    if transform == "score_1_3_to_0_1":
        return (v - 1.0) / 2.0
    if transform == "score_1_5_to_0_1":
        return (v - 1.0) / 4.0
    if transform == "score_0_1_to_0_2":
        return v * 2.0
    if transform == "minmax":
        raise ValueError(
            "minmax transform requires a vector/series; use apply_score_transform."
        )
    raise ValueError(
        f"Unknown score transform: {transform}. "
        f"Supported: {sorted(SUPPORTED_SCORE_TRANSFORMS)}"
    )


def apply_score_transform(values: pd.Series, transform: str) -> pd.Series:
    """
    Transform a pandas Series of scores.
    """
    if transform == "identity":
        return values.astype(float)
    if transform == "score_1_3_to_0_1":
        return (values.astype(float) - 1.0) / 2.0
    if transform == "score_1_5_to_0_1":
        return (values.astype(float) - 1.0) / 4.0
    if transform == "score_0_1_to_0_2":
        return values.astype(float) * 2.0
    if transform == "minmax":
        v = values.astype(float)
        lo = float(v.min())
        hi = float(v.max())
        if hi <= lo:
            return pd.Series([0.5] * len(v), index=v.index, dtype=float)
        return (v - lo) / (hi - lo)
    raise ValueError(
        f"Unknown score transform: {transform}. "
        f"Supported: {sorted(SUPPORTED_SCORE_TRANSFORMS)}"
    )
