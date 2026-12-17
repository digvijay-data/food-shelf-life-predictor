"""Model definitions and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import ENGINEERED_COLUMNS, DomainFeatures
from .simulate import FEATURE_COLUMNS, quality_status

CATEGORICAL = ["product", "category", "packaging"]
NUMERIC = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL]


class ProductMedianBaseline(BaseEstimator, RegressorMixin):
    """'Label says N days' baseline: median shelf life per product."""

    def fit(self, X: pd.DataFrame, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = s.groupby(X["product"]).median().to_dict()
        self.global_ = float(s.median())
        return self

    def predict(self, X: pd.DataFrame):
        return X["product"].map(self.medians_).fillna(self.global_).to_numpy(float)


def _log_target(model) -> TransformedTargetRegressor:
    # Shelf life is multiplicative in its drivers -> model it on a log scale.
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def build_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    onehot = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )
    ordinal = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    ordinal_domain = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    cat_mask = [True] * len(CATEGORICAL) + [False] * len(NUMERIC)

    return {
        "Product median (baseline)": ProductMedianBaseline(),
        "Ridge regression (log target)": _log_target(Pipeline([("prep", onehot), ("model", Ridge(alpha=1.0))])),
        "Random forest": _log_target(
            Pipeline(
                [
                    ("prep", ordinal),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=random_state
                        ),
                    ),
                ]
            )
        ),
        "Gradient boosting": _log_target(
            Pipeline(
                [
                    ("prep", ordinal),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            categorical_features=cat_mask, max_iter=600, learning_rate=0.05, random_state=random_state
                        ),
                    ),
                ]
            )
        ),
        "Gradient boosting + domain features": _log_target(
            Pipeline(
                [
                    ("domain", DomainFeatures()),
                    ("prep", ordinal_domain),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            categorical_features=cat_mask + [False] * len(ENGINEERED_COLUMNS),
                            max_iter=600,
                            learning_rate=0.05,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
        ),
    }


@dataclass
class RegressionScores:
    mae_days: float
    rmse_days: float
    mape_pct: float
    r2: float
    within_20pct: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def regression_scores(y_true, y_pred) -> RegressionScores:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return RegressionScores(
        mae_days=mean_absolute_error(y_true, y_pred),
        rmse_days=root_mean_squared_error(y_true, y_pred),
        mape_pct=100 * mean_absolute_percentage_error(y_true, y_pred),
        r2=r2_score(y_true, y_pred),
        within_20pct=100 * float(np.mean(np.abs(y_pred - y_true) <= 0.2 * y_true)),
    )


def status_scores(days_in_storage, y_true_sl, y_pred_sl) -> dict[str, float]:
    true_status = quality_status(days_in_storage, y_true_sl)
    pred_status = quality_status(days_in_storage, y_pred_sl)
    return {
        "accuracy": round(float(accuracy_score(true_status, pred_status)), 4),
        "macro_f1": round(float(f1_score(true_status, pred_status, average="macro")), 4),
    }
