"""End-to-end training pipeline.

    python -m shelflife.train            # generate data, compare models, train, report

Outputs
-------
data/food_shelf_life.csv          the dataset
models/shelf_life_model.joblib    best model bundle (model + metrics)
reports/metrics.json              all metrics
reports/model_comparison.csv      CV results for every candidate
reports/figures/*.png             figures used in the README
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split

from . import plots
from .modeling import build_models, regression_scores, status_scores
from .products import PRODUCT_BY_NAME
from .simulate import (
    FEATURE_COLUMNS,
    STATUS_ORDER,
    TARGET_COLUMN,
    generate_dataset,
    kinetic_shelf_life,
    quality_status,
)

ROOT = Path(__file__).resolve().parents[2]


def compare_models(X: pd.DataFrame, y: pd.Series, seed: int) -> pd.DataFrame:
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for name, model in build_models(seed).items():
        t0 = time.perf_counter()
        res = cross_validate(
            model,
            X,
            y,
            cv=cv,
            n_jobs=1,
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2", "mape": "neg_mean_absolute_percentage_error"},
        )
        rows.append(
            {
                "model": name,
                "mae_days": -res["test_mae"].mean(),
                "mae_std": res["test_mae"].std(),
                "mape_pct": -100 * res["test_mape"].mean(),
                "r2": res["test_r2"].mean(),
                "fit_seconds": (time.perf_counter() - t0) / 5,
            }
        )
        r = rows[-1]
        print(f"  {name:<38} MAE {r['mae_days']:.3f} d | MAPE {r['mape_pct']:.1f}% | R2 {r['r2']:.3f}")
    return pd.DataFrame(rows).sort_values("mae_days").reset_index(drop=True)


def main(n_samples: int = 12_000, seed: int = 42) -> dict:
    data_path = ROOT / "data" / "food_shelf_life.csv"
    fig_dir = ROOT / "reports" / "figures"

    print(f"1/5 Generating {n_samples:,} batches ...")
    df = generate_dataset(n_samples, seed)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["product"])
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    print("2/5 Comparing models with 5-fold cross-validation ...")
    comparison = compare_models(X_train, y_train, seed)
    (ROOT / "reports").mkdir(exist_ok=True)
    comparison.round(4).to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    best_name = comparison.loc[0, "model"]

    print(f"3/5 Training best model: {best_name}")
    model = clone(build_models(seed)[best_name]).fit(X_train, y_train)
    pred = model.predict(X_test)

    # 90 % interval: the ratio actual / predicted on out-of-fold training batches.
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(clone(build_models(seed)[best_name]), X_train, y_train, cv=folds)
    interval_factor = float(np.exp(np.quantile(np.abs(np.log(y_train / oof)), 0.90)))
    ratio = np.abs(np.log(y_test / pred))
    interval_coverage = float(np.mean(ratio <= np.log(interval_factor)))

    # What a printed label does: one fixed reference life per product, whatever the storage.
    label = test_df["product"].map(lambda p: PRODUCT_BY_NAME[p].ref_shelf_life_days)
    chilled = test_df["storage_temp_c"] <= 8
    label_mae = {
        "label_mae_all": float(np.mean(np.abs(label - y_test))),
        "model_mae_all": float(np.mean(np.abs(pred - y_test))),
        "label_mae_stored_at_8c_or_colder": float(np.mean(np.abs(label - y_test)[chilled])),
        "model_mae_stored_at_8c_or_colder": float(np.mean(np.abs(pred - y_test)[chilled])),
    }

    scores = regression_scores(y_test, pred).as_dict()
    status = status_scores(test_df["days_in_storage"], y_test, pred)
    baseline_mae = float(comparison.loc[comparison["model"].str.contains("baseline"), "mae_days"].iloc[0])

    per_product = (
        pd.DataFrame({"product": test_df["product"], "y": y_test, "p": pred})
        .groupby("product")
        .apply(lambda g: pd.Series(regression_scores(g["y"], g["p"]).as_dict()), include_groups=False)
    )

    print("4/5 Explaining the model ...")
    perm = permutation_importance(
        model, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=5, random_state=seed, n_jobs=1
    )
    importance = pd.Series(perm.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=False)

    print("5/5 Writing figures and metrics ...")
    plots.model_comparison(comparison, fig_dir / "model_comparison.png")
    plots.predicted_vs_actual(y_test, pred, fig_dir / "predicted_vs_actual.png")
    plots.error_by_product(per_product, fig_dir / "error_by_product.png")
    plots.feature_importance(importance, fig_dir / "feature_importance.png")

    curves = {}
    for name in ["Raw Chicken", "Paneer", "Pasteurized Milk", "Curd (Dahi)", "Orange Juice (Pasteurized)"]:
        p = PRODUCT_BY_NAME[name]
        temps = np.linspace(p.temp_range_c[0], min(p.temp_range_c[1], 15), 30)
        rec = dict(
            product=name,
            category=p.category,
            relative_humidity_pct=75.0,
            ph=p.ph_mean,
            water_activity=p.aw_mean,
            initial_microbial_load_log_cfu_g=p.n0_mean,
            packaging=p.packaging[0],
            preservative=0,
            temp_abuse_hours=0.0,
        )
        frame = pd.DataFrame([{**rec, "storage_temp_c": t} for t in temps])
        curves[name] = pd.DataFrame(
            {
                "storage_temp_c": temps,
                "model": model.predict(frame[FEATURE_COLUMNS]),
                "kinetic": kinetic_shelf_life(
                    p, temps, 75.0, p.ph_mean, p.aw_mean, p.n0_mean, np.repeat(p.packaging[0], len(temps)), 0, 0.0
                ),
            }
        )
    plots.temperature_curves(curves, fig_dir / "temperature_curves.png")

    cm = confusion_matrix(
        quality_status(test_df["days_in_storage"], y_test),
        quality_status(test_df["days_in_storage"], pred),
        labels=STATUS_ORDER,
    )
    plots.status_confusion(cm, STATUS_ORDER, fig_dir / "status_confusion.png")

    metrics = {
        "dataset": {
            "rows": len(df),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "products": int(df["product"].nunique()),
            "seed": seed,
        },
        "best_model": best_name,
        "test_regression": scores,
        "test_quality_status": status,
        "improvement_vs_baseline_pct": round(100 * (1 - scores["mae_days"] / baseline_mae), 1),
        "interval_90": {"factor": round(interval_factor, 3), "test_coverage": round(interval_coverage, 3)},
        "vs_printed_label": {k: round(v, 2) for k, v in label_mae.items()},
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
        "per_product": per_product.round(3).to_dict(orient="index"),
        "permutation_importance_mae_days": importance.round(4).to_dict(),
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": best_name,
            "metrics": metrics,
            "features": FEATURE_COLUMNS,
            "interval_factor": interval_factor,
        },
        ROOT / "models" / "shelf_life_model.joblib",
        compress=3,
    )

    print(
        json.dumps(
            {
                "best_model": best_name,
                **scores,
                **status,
                "improvement_vs_baseline_pct": metrics["improvement_vs_baseline_pct"],
            },
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-samples", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.n_samples, args.seed)
