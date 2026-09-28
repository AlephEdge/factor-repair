"""Calendar helpers shared by the current non-LLM research pipeline."""
from __future__ import annotations

import pandas as pd


def sliding_periods(
    test_start: str,
    calibration_start: str,
    history_months: int = 12,
    train_months: int = 6,
    explore_months: int = 6,
    confirm_months: int = 6,
    test_months: int | None = 6,
    test_end: str | None = None,
    fixed_calibration_end: str | None = None,
) -> dict[str, list[str]]:
    """Build consecutive research periods around a monthly test anchor."""
    lengths = {
        "history": history_months,
        "train": train_months,
        "explore": explore_months,
        "confirm": confirm_months,
    }
    if (
        any(
            type(value) is not int or value <= 0
            for name, value in lengths.items()
            if name != "confirm"
        )
        or type(confirm_months) is not int
        or confirm_months < 0
    ):
        raise ValueError("sliding period lengths must be positive integer months")
    if test_end is None and (type(test_months) is not int or test_months <= 0):
        raise ValueError("sliding test_months must be a positive integer")

    anchor = pd.Timestamp(test_start)
    if anchor.day != 1 or anchor != anchor.normalize():
        raise ValueError("sliding test_start must be the first day of a month")

    starts = {"test": anchor}
    for name, following in (
        ("confirm", "test"),
        ("explore", "confirm"),
        ("train", "explore"),
        ("history", "train"),
    ):
        starts[name] = starts[following] - pd.DateOffset(months=lengths[name])

    calibration_start_time = pd.Timestamp(calibration_start)
    calibration_end = (
        pd.Timestamp(fixed_calibration_end)
        if fixed_calibration_end is not None
        else starts["history"] - pd.Timedelta(days=1)
    )
    if calibration_start_time > calibration_end:
        raise ValueError("calibration period must precede sliding research periods")
    if calibration_end >= starts["history"]:
        raise ValueError("calibration overlaps sliding research periods")

    def period(name: str) -> list[str]:
        start = starts[name]
        if name == "test" and test_end is not None:
            end = pd.Timestamp(test_end)
            if end < start:
                raise ValueError("observation_end must not precede a test anchor")
        else:
            months = test_months if name == "test" else lengths[name]
            end = start + pd.DateOffset(months=months) - pd.Timedelta(days=1)
        return [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]

    return {
        "calibration": [
            calibration_start_time.strftime("%Y-%m-%d"),
            calibration_end.strftime("%Y-%m-%d"),
        ],
        **{
            name: period(name)
            for name in ("history", "train", "explore", "confirm", "test")
            if name != "confirm" or confirm_months > 0
        },
    }
