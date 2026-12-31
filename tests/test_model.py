"""Model quality gates and inference API."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from shelflife.modeling import build_models, regression_scores
from shelflife.predictor import DEFAULT_MODEL_PATH, ShelfLifePredictor
from shelflife.simulate import FEATURE_COLUMNS, generate_dataset

BEST = "Gradient boosting + domain features"


@pytest.fixture(scope="module")
def small_fit():
    df = generate_dataset(3000, seed=1)
    tr, te = train_test_split(df, test_size=0.25, random_state=1, stratify=df["product"])
    model = build_models(1)[BEST].fit(tr[FEATURE_COLUMNS], tr["shelf_life_days"])
    return model, te


def test_model_beats_baseline_by_wide_margin(small_fit):
    model, te = small_fit
    scores = regression_scores(te["shelf_life_days"], model.predict(te[FEATURE_COLUMNS]))
    baseline = build_models(1)["Product median (baseline)"].fit(te[FEATURE_COLUMNS], te["shelf_life_days"])
    base_scores = regression_scores(te["shelf_life_days"], baseline.predict(te[FEATURE_COLUMNS]))
    assert scores.r2 > 0.85
    assert scores.mae_days < 0.5 * base_scores.mae_days


def test_model_learns_temperature_direction(small_fit):
    model, te = small_fit
    rows = te[FEATURE_COLUMNS].head(50).copy()
    cold, warm = rows.copy(), rows.copy()
    cold["storage_temp_c"] = 2.0
    warm["storage_temp_c"] = 14.0
    assert np.mean(model.predict(cold) > model.predict(warm)) > 0.9


needs_model = pytest.mark.skipif(not Path(DEFAULT_MODEL_PATH).exists(), reason="run `make train` first")

RECORD = dict(
    product="Paneer",
    storage_temp_c=12.0,
    relative_humidity_pct=75.0,
    ph=5.8,
    water_activity=0.97,
    initial_microbial_load_log_cfu_g=3.8,
    packaging="Air",
    preservative=0,
    temp_abuse_hours=6.0,
)


@needs_model
def test_predictor_end_to_end():
    pred = ShelfLifePredictor()
    out = pred.predict(RECORD | {"storage_temp_c": 4.0, "temp_abuse_hours": 0.0}, days_in_storage=1.0)
    assert out.low_days < out.shelf_life_days < out.high_days
    assert 0.25 <= out.shelf_life_days <= 120
    assert out.remaining_days == pytest.approx(max(out.shelf_life_days - 1.0, 0))
    assert out.status in {"Fresh", "Consume Soon", "Spoiled"}


@needs_model
def test_temperature_curve_and_recommendations():
    pred = ShelfLifePredictor()
    curve = pred.temperature_curve(RECORD)
    assert curve["shelf_life_days"].iloc[0] > curve["shelf_life_days"].iloc[-1]
    tips = pred.recommendations(RECORD)
    assert tips and any("°C" in t for t in tips)


@needs_model
def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing input columns"):
        ShelfLifePredictor().predict_shelf_life({"product": "Paneer"})
