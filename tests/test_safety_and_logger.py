"""Safety rules, logger integration and input checks."""

import numpy as np
import pandas as pd
import pytest

from shelflife.logger import evaluate_trace, read_trace
from shelflife.predictor import ShelfLifePredictor
from shelflife.products import get_product
from shelflife.simulate import kinetic_shelf_life


def batch(product="Raw Chicken", temp=4.0, abuse=0.0, **kw):
    p = get_product(product)
    return {
        **dict(
            product=product,
            storage_temp_c=temp,
            relative_humidity_pct=75.0,
            ph=p.ph_mean,
            water_activity=p.aw_mean,
            initial_microbial_load_log_cfu_g=p.n0_mean,
            packaging=p.packaging[0],
            preservative=0,
            temp_abuse_hours=abuse,
        ),
        **kw,
    }


@pytest.fixture(scope="module")
def model():
    return ShelfLifePredictor()


def test_warm_chicken_is_never_called_fresh(model):
    out = model.predict(batch(abuse=12), days_in_storage=0.5)
    assert out.status == "Safety Hold"
    assert out.remaining_days == 0
    assert "12 h" in out.safety_note


@pytest.mark.parametrize(("abuse", "expected"), [(0, "Fresh"), (3, "Consume Soon"), (5, "Safety Hold")])
def test_two_and_four_hour_rule(model, abuse, expected):
    assert model.predict(batch(abuse=abuse), days_in_storage=0.2).status == expected


def test_rice_left_at_room_temperature_is_held(model):
    assert model.predict(batch("Cooked Rice", temp=25), days_in_storage=0.2).status == "Safety Hold"


def test_acid_and_dry_foods_are_not_held(model):
    assert model.predict(batch("White Bread", temp=25), days_in_storage=1).status == "Fresh"
    assert model.predict(batch("Curd (Dahi)", abuse=5), days_in_storage=1).safety == "ok"


def test_batch_and_single_scoring_agree(model):
    rows = [batch(abuse=a) | {"days_in_storage": d} for a in (0, 3, 6) for d in (0.5, 4.0, 9.0)]
    table = model.score_batches(pd.DataFrame(rows))
    single = [model.predict(r, r["days_in_storage"]) for r in rows]
    assert table["status"].tolist() == [s.status for s in single]
    np.testing.assert_allclose(table["remaining_days"], [s.remaining_days for s in single], atol=0.006)


def test_out_of_range_inputs_are_flagged(model):
    ok, cold = model.input_warnings([batch("Tomato", temp=12), batch("Tomato", temp=4)])
    assert ok == ""
    assert "temperature outside" in cold


def test_bad_batches_raise_clear_errors(model):
    with pytest.raises(ValueError, match="Unknown product"):
        model.predict_shelf_life([batch() | {"product": "Pizza"}])
    with pytest.raises(ValueError, match="storage_temp_c"):
        model.predict_shelf_life([batch() | {"storage_temp_c": np.nan}])


def test_interval_covers_about_90_pct(model):
    assert 0.87 <= model.metrics["interval_90"]["test_coverage"] <= 0.93


# ---------------------------------------------------------------- logger


def trace(hours, temps):
    return pd.DataFrame({"hours": hours, "temp_c": temps})


def test_constant_trace_matches_the_kinetic_model():
    b = batch()
    p = get_product("Raw Chicken")
    life = float(kinetic_shelf_life(p, 4.0, 75.0, p.ph_mean, p.aw_mean, p.n0_mean, p.packaging[0], 0, 0.0))
    res = evaluate_trace(b, trace([0, 24, 48], [4, 4, 4]))
    assert res.life_used_pct == pytest.approx(100 * 2 / life, rel=1e-6)
    assert res.remaining_days == pytest.approx(life - 2, rel=1e-6)
    assert res.equivalent_temp_c == pytest.approx(4, abs=0.1)


def test_warm_spell_costs_life_and_triggers_the_hold():
    cold = evaluate_trace(batch(), trace([0, 10, 20], [4, 4, 4]))
    warm = evaluate_trace(batch(), trace([0, 1, 9, 10, 20], [4, 20, 20, 4, 4]))
    assert warm.life_used_pct > 2 * cold.life_used_pct
    assert warm.status == "Safety Hold"
    assert warm.equivalent_temp_c > warm.mean_temp_c  # growth is convex in temperature


@pytest.mark.parametrize(
    "bad", [trace([0], [4]), trace([0, 0], [4, 4]), trace([0, 1], [4, 200]), pd.DataFrame({"t": [1, 2]})]
)
def test_bad_traces_are_rejected(bad):
    with pytest.raises(ValueError, match="Logger file"):
        read_trace(bad)
