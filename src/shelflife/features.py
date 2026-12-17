"""Domain-informed feature engineering.

A food technologist does not think in raw degrees Celsius: what matters is how
far the storage temperature is above the minimum growth temperature of the
spoilage flora, and how much "log headroom" remains before the spoilage level.
These transforms encode that knowledge so tree models need fewer splits to
capture the (strongly non-linear) temperature response.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .products import ABUSE_TEMP_C, PRODUCT_BY_NAME

ENGINEERED_COLUMNS = [
    "temp_growth_index",
    "log_temp_growth_index",
    "log_headroom",
    "abuse_growth_days",
    "aw_x_temp",
]


class DomainFeatures(BaseEstimator, TransformerMixin):
    """Append kinetics-inspired features to a raw feature frame."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        t_min = X["product"].map(lambda p: PRODUCT_BY_NAME[p].t_min_c).astype(float)
        t_ref = X["product"].map(lambda p: PRODUCT_BY_NAME[p].ref_temp_c).astype(float)
        spoil = X["product"].map(lambda p: PRODUCT_BY_NAME[p].spoilage_log).astype(float)
        span = t_ref - t_min

        growth = (np.maximum(X["storage_temp_c"] - t_min, 0.15 * span) / span) ** 2
        abuse_growth = (np.maximum(ABUSE_TEMP_C - t_min, 0.15 * span) / span) ** 2

        X["temp_growth_index"] = growth
        X["log_temp_growth_index"] = np.log(growth)
        X["log_headroom"] = np.log(np.maximum(spoil - X["initial_microbial_load_log_cfu_g"], 0.1))
        X["abuse_growth_days"] = X["temp_abuse_hours"] / 24.0 * abuse_growth
        X["aw_x_temp"] = X["water_activity"] * X["storage_temp_c"]
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.asarray(base + ENGINEERED_COLUMNS, dtype=object)
