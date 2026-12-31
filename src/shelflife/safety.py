"""Food-safety rules that override the shelf-life prediction.

Shelf life here means *spoilage*: smell, slime, mould, souring. Pathogens such as
Salmonella, Listeria or Bacillus cereus can reach a dangerous level while the food still
looks and smells fresh, so a warm batch must never be called "Fresh" just because most of
its spoilage budget is left.

The limits are standard time/temperature rules for ready-to-spoil chilled food:

* **2-hour / 4-hour rule** (FSANZ, for food between 5 and 60 C): under 2 h total it may go
  back to the chiller, from 2 to 4 h use it straight away, over 4 h discard it.
* **8 C** is the legal maximum for chilled holding in the UK, 5 C the usual target.

They are deliberately simple and conservative. They do not replace a HACCP plan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHILL_TARGET_C = 5.0
CHILL_LIMIT_C = 8.0
USE_NOW_HOURS = 2.0
DISCARD_HOURS = 4.0

SAFETY_HOLD = "Safety Hold"

# Moist, low-acid foods that support pathogen growth and rely on refrigeration.
# Not listed: curd, orange juice and fermented batter (acid), bread, whole tomatoes.
TEMPERATURE_CONTROLLED = frozenset(
    {
        "Pasteurized Milk",
        "Paneer",
        "Raw Chicken",
        "Minced Mutton",
        "Fresh Fish (Rohu)",
        "Cooked Rice",
        "Spinach",
    }
)


def warm_hours(storage_temp_c, days_in_storage, temp_abuse_hours) -> np.ndarray:
    """Hours the batch has spent warm: the logged break plus storage above the chill limit."""
    stored = np.where(np.asarray(storage_temp_c, float) > CHILL_LIMIT_C, np.asarray(days_in_storage, float) * 24, 0.0)
    return stored + np.asarray(temp_abuse_hours, float)


def safety_level(product, warm_h) -> np.ndarray:
    """'ok', 'use_now' or 'discard' for each batch."""
    controlled = np.isin(np.asarray(product, dtype=object).astype(str), list(TEMPERATURE_CONTROLLED))
    warm_h = np.asarray(warm_h, float)
    return np.select(
        [controlled & (warm_h > DISCARD_HOURS), controlled & (warm_h > USE_NOW_HOURS)],
        ["discard", "use_now"],
        default="ok",
    )


def apply_safety(status, level) -> np.ndarray:
    """Combine the quality status with the safety level (safety always wins)."""
    status = np.asarray(status, dtype=object)
    level = np.asarray(level, dtype=object)
    out = np.where((level == "use_now") & (status == "Fresh"), "Consume Soon", status)
    return np.where((level == "discard") & (status != "Spoiled"), SAFETY_HOLD, out)


def safety_message(level: str, warm_h: float) -> str | None:
    if level == "discard":
        return (
            f"About {warm_h:.0f} h above {CHILL_LIMIT_C:.0f} °C, past the {DISCARD_HOURS:.0f}-hour limit "
            "for this food. "
            "Pathogens can grow with no change in look or smell, so do not sell it on the shelf-life estimate."
        )
    if level == "use_now":
        return f"About {warm_h:.1f} h above {CHILL_LIMIT_C:.0f} °C: use it now, do not put it back into long storage."
    return None


def assess(df: pd.DataFrame, status) -> pd.DataFrame:
    """Batch version: final status, warm hours and safety level per row."""
    hours = warm_hours(df["storage_temp_c"], df["days_in_storage"], df["temp_abuse_hours"])
    level = safety_level(df["product"], hours)
    return pd.DataFrame(
        {"status": apply_safety(status, level), "warm_hours": np.round(hours, 1), "safety": level}, index=df.index
    )
