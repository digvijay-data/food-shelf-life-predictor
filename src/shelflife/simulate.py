"""Generate a realistic food shelf-life dataset from predictive-microbiology kinetics.

Why simulate?  Public shelf-life datasets are tiny, product-specific and rarely
include storage conditions.  This module produces a large, reproducible dataset
whose ground truth follows well-established predictive-microbiology models, so
an ML model has real structure to learn and every number can be explained.

Kinetics used
-------------
* **Temperature** - Ratkowsky square-root model:  sqrt(mu) = b (T - Tmin),
  so the relative growth rate versus the reference temperature is
  ((T - Tmin) / (Tref - Tmin))^2.
* **pH and water activity** - gamma concept (Zwietering et al., 1992):
  each hurdle multiplies the growth rate by a factor in [0, 1].
* **Packaging / preservatives** - multiplicative rate reductions.
* **Initial load** - more growth "budget" is left when the product starts cleaner.
* **Cold-chain abuse** - hours at 25 C use up part of the budget at the faster
  25 C rate before the product reaches its storage temperature.
* **Relative humidity** - dry storage wilts leafy produce, humid storage
  accelerates mould on bakery goods.

Shelf life (days) = remaining growth budget / growth rate at storage, multiplied
by log-normal noise for batch-to-batch variability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .products import (
    ABUSE_TEMP_C,
    PACKAGING_FACTORS,
    PRESERVATIVE_FACTOR,
    PRODUCTS,
    Product,
)

MIN_SHELF_LIFE_DAYS = 0.25
MAX_SHELF_LIFE_DAYS = 120.0
NOISE_SIGMA = 0.10  # log-normal batch variability (~10 %)

FEATURE_COLUMNS = [
    "product",
    "category",
    "storage_temp_c",
    "relative_humidity_pct",
    "ph",
    "water_activity",
    "initial_microbial_load_log_cfu_g",
    "packaging",
    "preservative",
    "temp_abuse_hours",
]
TARGET_COLUMN = "shelf_life_days"
STATUS_FEATURES = FEATURE_COLUMNS + ["days_in_storage"]
STATUS_COLUMN = "quality_status"
STATUS_ORDER = ["Fresh", "Consume Soon", "Spoiled"]


def _temperature_factor(temp_c: np.ndarray | float, product: Product) -> np.ndarray:
    """Relative growth rate vs. reference temperature (Ratkowsky square-root)."""
    span = product.ref_temp_c - product.t_min_c
    t = np.maximum(np.asarray(temp_c, dtype=float) - product.t_min_c, 0.15 * span)
    return (t / span) ** 2


def _gamma(value: np.ndarray | float, v_min: float, v_opt: float) -> np.ndarray:
    return np.clip((np.asarray(value, dtype=float) - v_min) / (v_opt - v_min), 0.05, 1.0)


def _humidity_factor(rh: np.ndarray | float, product: Product) -> np.ndarray:
    rh = np.asarray(rh, dtype=float)
    if product.humidity_sensitive == "dry":  # leafy/fresh produce wilts below ~90 % RH
        return 1.0 + 0.02 * np.clip(90.0 - rh, 0, None)
    if product.humidity_sensitive == "moist":  # mould growth accelerates above ~60 % RH
        return 1.0 + 0.015 * np.clip(rh - 60.0, 0, None)
    return np.ones_like(rh)


def kinetic_shelf_life(
    product: Product,
    storage_temp_c,
    relative_humidity_pct,
    ph,
    water_activity,
    initial_microbial_load_log_cfu_g,
    packaging,
    preservative,
    temp_abuse_hours,
) -> np.ndarray:
    """Deterministic (noise-free) shelf life in days for one product type.

    Accepts scalars or equal-length arrays.  This is the "ground-truth" process
    and is also used in tests to check monotonic food-science behaviour.
    """
    pack = np.vectorize(PACKAGING_FACTORS.__getitem__, otypes=[float])(np.asarray(packaging))
    pres = np.where(np.asarray(preservative, dtype=bool), PRESERVATIVE_FACTOR, 1.0)

    hurdle = (
        _gamma(ph, product.ph_min, product.ph_opt)
        / _gamma(product.ph_mean, product.ph_min, product.ph_opt)
        * _gamma(water_activity, product.aw_min, 1.0)
        / _gamma(product.aw_mean, product.aw_min, 1.0)
        * pack
        * pres
        * _humidity_factor(relative_humidity_pct, product)
    )
    rate_storage = _temperature_factor(storage_temp_c, product) * hurdle
    rate_abuse = _temperature_factor(ABUSE_TEMP_C, product) * hurdle

    headroom = np.maximum(product.spoilage_log - np.asarray(initial_microbial_load_log_cfu_g, float), 0.1)
    budget = product.ref_shelf_life_days * headroom / (product.spoilage_log - product.n0_mean)
    used = np.asarray(temp_abuse_hours, dtype=float) / 24.0 * rate_abuse
    remaining = np.maximum(budget - used, 0.02 * budget)
    return np.clip(remaining / rate_storage, MIN_SHELF_LIFE_DAYS, MAX_SHELF_LIFE_DAYS)


def quality_status(days_in_storage, shelf_life_days) -> np.ndarray:
    """Fresh (<50 % of life used), Consume Soon (50-100 %), Spoiled (>=100 %)."""
    frac = np.asarray(days_in_storage, float) / np.asarray(shelf_life_days, float)
    return np.select([frac < 0.5, frac < 1.0], STATUS_ORDER[:2], default=STATUS_ORDER[2])


def _simulate_product(product: Product, n: int, rng: np.random.Generator) -> pd.DataFrame:
    lo, hi = product.temp_range_c
    # Most real storage sits near the cold end; a tail covers abuse / ambient storage.
    temp = lo + (hi - lo) * rng.beta(1.2, 2.6, n)
    rh = np.clip(rng.normal(75, 12, n), 35, 98)
    ph = rng.normal(product.ph_mean, product.ph_sd, n)
    aw = np.clip(rng.normal(product.aw_mean, product.aw_sd, n), product.aw_min + 0.01, 0.999)
    n0 = np.clip(rng.normal(product.n0_mean, product.n0_sd, n), 0.5, product.spoilage_log - 0.5)
    pack = rng.choice(product.packaging, n)
    pres = rng.random(n) < (0.35 if product.preservative_allowed else 0.0)
    abuse = np.where(rng.random(n) < 0.4, np.minimum(rng.exponential(6.0, n), 48.0), 0.0)

    true_sl = kinetic_shelf_life(product, temp, rh, ph, aw, n0, pack, pres, abuse)
    observed = np.clip(true_sl * rng.lognormal(0.0, NOISE_SIGMA, n), MIN_SHELF_LIFE_DAYS, MAX_SHELF_LIFE_DAYS)
    days_in_storage = rng.uniform(0, 1.4, n) * observed

    return pd.DataFrame(
        {
            "product": product.name,
            "category": product.category,
            "storage_temp_c": temp.round(1),
            "relative_humidity_pct": rh.round(0),
            "ph": ph.round(2),
            "water_activity": aw.round(3),
            "initial_microbial_load_log_cfu_g": n0.round(2),
            "packaging": pack,
            "preservative": pres.astype(int),
            "temp_abuse_hours": abuse.round(1),
            "shelf_life_days": observed.round(2),
            "days_in_storage": days_in_storage.round(1),
        }
    )


def generate_dataset(n_samples: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """Return a shuffled dataset with ~equal rows per product."""
    rng = np.random.default_rng(seed)
    per_product = int(np.ceil(n_samples / len(PRODUCTS)))
    frames = [_simulate_product(p, per_product, rng) for p in PRODUCTS]
    df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed)
    df = df.head(n_samples).reset_index(drop=True)
    df.insert(0, "batch_id", [f"B{idx:05d}" for idx in range(1, len(df) + 1)])
    df[STATUS_COLUMN] = quality_status(df["days_in_storage"], df["shelf_life_days"])
    return df
