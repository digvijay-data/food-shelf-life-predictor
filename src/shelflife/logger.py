"""Remaining life from a temperature-logger trace.

A single "storage temperature" hides what happens in a real cold chain. Here the kinetic
rate is integrated over the logged temperatures: every interval uses up
``hours / shelf life at that temperature`` of the batch, and the batch is finished when the
used fraction reaches 1 (time-temperature integration).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .products import get_product
from .safety import CHILL_LIMIT_C, safety_level, safety_message
from .simulate import MAX_SHELF_LIFE_DAYS, kinetic_shelf_life, quality_status

REQUIRED = ("hours", "temp_c")


@dataclass
class TraceResult:
    life_used_pct: float
    remaining_days: float
    status: str
    warm_hours: float
    safety: str
    safety_note: str | None
    mean_temp_c: float
    equivalent_temp_c: float  # constant temperature that would have used the same life
    timeline: pd.DataFrame  # hours, temp_c, life_used_pct


def read_trace(source) -> pd.DataFrame:
    """Load and validate a logger export with columns ``hours`` and ``temp_c``."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"Logger file needs the columns {list(REQUIRED)}; missing {missing}")
    df = df[list(REQUIRED)].apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise ValueError("Logger file has empty or non-numeric readings")
    df = df.sort_values("hours").reset_index(drop=True)
    if len(df) < 2 or df["hours"].duplicated().any():
        raise ValueError("Logger file needs at least two readings with different times")
    if not df["temp_c"].between(-40, 70).all():
        raise ValueError("Logger file has temperatures outside -40 to 70 °C")
    return df


def life_at(record: dict, temp_c) -> np.ndarray:
    """Shelf life in days at each constant temperature, with no cold-chain break."""
    product = get_product(record["product"])
    temp_c = np.atleast_1d(np.asarray(temp_c, float))
    return kinetic_shelf_life(
        product,
        temp_c,
        record["relative_humidity_pct"],
        record["ph"],
        record["water_activity"],
        record["initial_microbial_load_log_cfu_g"],
        np.repeat(record["packaging"], len(temp_c)),
        record["preservative"],
        0.0,
    )


def evaluate_trace(record: dict, trace, future_temp_c: float | None = None) -> TraceResult:
    """Integrate life used over a trace; remaining days assume ``future_temp_c`` from now on."""
    df = read_trace(trace)
    hours, temps = df["hours"].to_numpy(float), df["temp_c"].to_numpy(float)
    dt = np.diff(hours)
    mid = (temps[1:] + temps[:-1]) / 2
    used = np.concatenate([[0.0], np.cumsum(dt / 24.0 / life_at(record, mid))])
    total_days = (hours[-1] - hours[0]) / 24.0
    mean_t = float(np.average(mid, weights=dt))
    future = mean_t if future_temp_c is None else future_temp_c
    remaining = max(1.0 - used[-1], 0.0) * float(life_at(record, future)[0])

    grid = np.linspace(min(temps.min(), 0.0), max(temps.max(), 1.0), 400)
    grid_used = total_days / life_at(record, grid)
    equivalent = float(grid[np.argmin(np.abs(grid_used - used[-1]))])

    warm = float(dt[mid > CHILL_LIMIT_C].sum())
    level = str(safety_level([record["product"]], [warm])[0])
    status = str(quality_status([used[-1]], [1.0])[0])
    if level == "discard" and status != "Spoiled":
        status = "Safety Hold"
    elif level == "use_now" and status == "Fresh":
        status = "Consume Soon"
    timeline = df.assign(life_used_pct=np.minimum(100 * used, 100.0).round(2))
    return TraceResult(
        life_used_pct=float(min(100 * used[-1], 999.0)),
        remaining_days=float(min(remaining, MAX_SHELF_LIFE_DAYS)),
        status=status,
        warm_hours=warm,
        safety=level,
        safety_note=safety_message(level, warm),
        mean_temp_c=mean_t,
        equivalent_temp_c=equivalent,
        timeline=timeline,
    )
