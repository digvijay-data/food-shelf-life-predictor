"""Check the simulator's assumptions against measured, public data.

    pip install pyreadr
    python scripts/check_against_real_data.py

1. **Growth equations** - fits this project's temperature x water-activity x pH equation to
   the measured E. coli growth rates in the ``ross`` data set (Ross et al. 2003, from the R
   package nlsMicrobio) and scores it on growth rates it was not fitted to.
2. **Reference shelf lives** - compares the prediction for a typical batch with the storage
   times in USDA FoodKeeper (data/foodkeeper_reference.csv).
3. **Real refrigerators** - replays the 24 h temperature logs of two household fridges
   (Jofre et al. 2019, from the R package biogrowth) through the logger module.

The R packages are GPL-3, so their data is downloaded at run time and not stored here.
"""

from __future__ import annotations

import json
import tempfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadr
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from shelflife.logger import evaluate_trace
from shelflife.predictor import ShelfLifePredictor
from shelflife.products import get_product
from shelflife.simulate import _gamma

ROOT = Path(__file__).resolve().parents[1]
CRAN = "https://raw.githubusercontent.com/cran/{pkg}/master/data/{name}.rda"


def load_rda(pkg: str, name: str) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.rda"
        urllib.request.urlretrieve(CRAN.format(pkg=pkg, name=name), path)
        return pyreadr.read_r(str(path))[name]


def typical(product_name: str, temp_c: float) -> dict:
    p = get_product(product_name)
    return dict(
        product=p.name,
        storage_temp_c=temp_c,
        relative_humidity_pct=75.0,
        ph=p.ph_mean,
        water_activity=p.aw_mean,
        initial_microbial_load_log_cfu_g=p.n0_mean,
        packaging=p.packaging[0],
        preservative=0,
        temp_abuse_hours=0.0,
    )


def sqrt_rate(x, b, t_min, aw_min, ph_min, ph_opt):
    temp, aw, ph = x
    return b * np.maximum(temp - t_min, 0.1) * np.sqrt(_gamma(aw, aw_min, 1.0) * _gamma(ph, ph_min, ph_opt))


def growth_equations() -> dict:
    d = load_rda("nlsMicrobio", "ross")
    n_all = len(d)
    d = d[d["T"] <= 37]  # the square-root model only describes growth below the optimum
    x, y = d[["T", "aw", "pH"]].to_numpy(float).T, d["sqrtmumax"].to_numpy(float)
    start = [0.04, 4.0, 0.95, 4.0, 7.0]
    pred = np.zeros_like(y)
    for fit, held in KFold(10, shuffle=True, random_state=0).split(y):
        params, _ = curve_fit(sqrt_rate, x[:, fit], y[fit], p0=start, maxfev=20_000)
        pred[held] = sqrt_rate(x[:, held], *params)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(y, pred, s=16, alpha=0.6, color="#257de0")
    lim = [0, max(y.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, color="#888", lw=1, ls="--")
    ax.set(xlabel="Measured √growth rate", ylabel="Predicted (rate not used in the fit)", xlim=lim, ylim=lim)
    ax.set_title("Growth equations on real measurements", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "real_growth_rates.png", dpi=150)
    return {
        "measurements_used": len(y),
        "measurements_total": n_all,
        "cv_r2": round(float(r2_score(y, pred)), 3),
        "median_abs_error_of_growth_rate_pct": round(100 * float(np.median(np.abs(pred**2 / y**2 - 1))), 1),
    }


def foodkeeper(model: ShelfLifePredictor) -> list[dict]:
    rows = []
    for r in pd.read_csv(ROOT / "data" / "foodkeeper_reference.csv").to_dict("records"):
        days = float(model.predict_shelf_life(typical(r["product"], r["temp_c"]))[0])
        verdict = (
            "within" if r["days_min"] <= days <= r["days_max"] else "longer" if days > r["days_max"] else "shorter"
        )
        rows.append({**r, "model_days": round(days, 1), "model_vs_usda": verdict})
    return rows


def household_fridges() -> list[dict]:
    d = load_rda("biogrowth", "refrigeratorSpain")
    out = []
    for fridge in ("A1", "A2"):
        trace = pd.DataFrame({"hours": d["time"], "temp_c": d[fridge]})
        row = {"fridge": fridge, "mean_temp_c": round(float(d[fridge].mean()), 1)}
        for product in ("Pasteurized Milk", "Raw Chicken"):
            real = evaluate_trace(typical(product, 4.0), trace).life_used_pct
            label = evaluate_trace(typical(product, 4.0), trace.assign(temp_c=4.0)).life_used_pct
            row[f"{product}: life used vs 4 °C"] = round(real / label, 2)
        out.append(row)
    return out


def main() -> None:
    result = {
        "growth_equations": growth_equations(),
        "usda_foodkeeper": foodkeeper(ShelfLifePredictor()),
        "household_fridges": household_fridges(),
    }
    path = ROOT / "reports" / "real_data_checks.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
