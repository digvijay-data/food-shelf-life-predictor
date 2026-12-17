"""The ground-truth kinetics must behave like real food."""

import numpy as np
import pandas as pd
import pytest

from shelflife.products import PRODUCTS, get_product
from shelflife.simulate import FEATURE_COLUMNS, STATUS_ORDER, generate_dataset, kinetic_shelf_life, quality_status


def _sl(product_name="Raw Chicken", **overrides):
    p = get_product(product_name)
    kw = dict(
        storage_temp_c=4.0,
        relative_humidity_pct=75.0,
        ph=p.ph_mean,
        water_activity=p.aw_mean,
        initial_microbial_load_log_cfu_g=p.n0_mean,
        packaging=p.packaging[0],
        preservative=0,
        temp_abuse_hours=0.0,
    )
    kw.update(overrides)
    return float(kinetic_shelf_life(p, **kw))


@pytest.mark.parametrize("product", PRODUCTS, ids=lambda p: p.name)
def test_reference_conditions_reproduce_reference_shelf_life(product):
    sl = _sl(product.name, storage_temp_c=product.ref_temp_c, packaging="Air")  # reference = air pack
    if product.humidity_sensitive is None:
        assert sl == pytest.approx(product.ref_shelf_life_days, rel=1e-6)
    else:  # humidity modifier moves it a little at 75 % RH
        assert sl == pytest.approx(product.ref_shelf_life_days, rel=0.35)


@pytest.mark.parametrize("product", PRODUCTS, ids=lambda p: p.name)
def test_warmer_storage_shortens_shelf_life(product):
    lo, hi = product.temp_range_c
    temps = np.linspace(lo, hi, 15)
    sl = [_sl(product.name, storage_temp_c=t) for t in temps]
    assert all(a >= b for a, b in zip(sl, sl[1:], strict=False))
    assert sl[0] > sl[-1]


def test_hurdles_extend_shelf_life():
    base = _sl("Paneer", packaging="Air")
    assert _sl("Paneer", packaging="MAP") > base
    assert _sl("Paneer", packaging="Vacuum") > base
    assert _sl("Paneer", preservative=1) > base
    assert _sl("Paneer", ph=5.2) > base
    assert _sl("Paneer", water_activity=0.95) > base


def test_dirtier_start_and_abuse_shorten_shelf_life():
    base = _sl("Raw Chicken")
    assert _sl("Raw Chicken", initial_microbial_load_log_cfu_g=5.0) < base
    assert _sl("Raw Chicken", temp_abuse_hours=12) < base


def test_humidity_effects():
    assert _sl("White Bread", storage_temp_c=25, relative_humidity_pct=90) < _sl(
        "White Bread", storage_temp_c=25, relative_humidity_pct=55
    )
    assert _sl("Spinach", relative_humidity_pct=50) < _sl("Spinach", relative_humidity_pct=95)


def test_quality_status_thresholds():
    assert list(quality_status([0, 4.9, 5, 9.9, 10, 15], [10] * 6)) == [
        "Fresh",
        "Fresh",
        "Consume Soon",
        "Consume Soon",
        "Spoiled",
        "Spoiled",
    ]


def test_dataset_schema_and_reproducibility():
    a = generate_dataset(600, seed=7)
    b = generate_dataset(600, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 600
    assert set(FEATURE_COLUMNS) <= set(a.columns)
    assert a["shelf_life_days"].between(0.25, 120).all()
    assert set(a["quality_status"]) <= set(STATUS_ORDER)
    assert a.isna().sum().sum() == 0
    assert a["product"].nunique() == len(PRODUCTS)
