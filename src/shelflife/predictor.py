"""High-level inference API used by the CLI and the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .products import PACKAGING_FACTORS, get_product
from .safety import apply_safety, assess, safety_level, safety_message, warm_hours
from .simulate import FEATURE_COLUMNS, quality_status

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "shelf_life_model.joblib"


@dataclass
class Prediction:
    shelf_life_days: float
    days_in_storage: float
    remaining_days: float
    status: str
    life_used_pct: float
    low_days: float  # 90 % interval from held-out batches
    high_days: float
    safety: str = "ok"  # ok | use_now | discard
    safety_note: str | None = None


class ShelfLifePredictor:
    """Wraps the trained pipeline with food-tech helpers (what-if, advice)."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name: str = bundle.get("model_name", "model")
        self.metrics: dict = bundle.get("metrics", {})
        self.interval_factor: float = float(bundle.get("interval_factor", 1.25))

    # ------------------------------------------------------------------ core
    @staticmethod
    def _frame(records: dict | list[dict] | pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame([records]) if isinstance(records, dict) else pd.DataFrame(records)
        if "product" in df:  # also raises a clear error for unknown products
            df["category"] = df["product"].map(lambda p: get_product(p).category)
        missing = [c for c in FEATURE_COLUMNS if c not in df]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        numeric = ["storage_temp_c", "ph", "water_activity", "initial_microbial_load_log_cfu_g", "temp_abuse_hours"]
        blank = [c for c in numeric if pd.to_numeric(df[c], errors="coerce").isna().any()]
        if blank:
            raise ValueError(f"Empty or non-numeric values in: {blank}")
        return df[FEATURE_COLUMNS]

    @staticmethod
    def input_warnings(records) -> list[str]:
        """One text per batch: which inputs lie outside the range the model was trained on."""
        df = ShelfLifePredictor._frame(records)
        out = []
        for r in df.to_dict("records"):
            p = get_product(r["product"])
            lo, hi = p.temp_range_c
            issues = []
            if not lo - 0.05 <= r["storage_temp_c"] <= hi + 0.05:
                issues.append(f"temperature outside {lo:g} to {hi:g} °C")
            if abs(r["ph"] - p.ph_mean) > 4 * p.ph_sd + 1e-9:
                issues.append(f"pH far from {p.ph_mean:g}")
            if not max(p.aw_min, p.aw_mean - 4 * p.aw_sd) - 1e-9 <= r["water_activity"] <= 1:
                issues.append(f"water activity far from {p.aw_mean:g}")
            if r["initial_microbial_load_log_cfu_g"] >= p.spoilage_log:
                issues.append("microbial load already at the spoilage level")
            if r["packaging"] not in p.packaging:
                issues.append(f"packaging not modelled ({', '.join(p.packaging)})")
            out.append("; ".join(issues))
        return out

    def score_batches(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a table of batches: shelf life, interval, status, safety and input warnings."""
        out = df.copy()
        life = self.predict_shelf_life(df)
        out["predicted_shelf_life_days"] = life.round(2)
        out["low_days"] = (life / self.interval_factor).round(2)
        out["high_days"] = (life * self.interval_factor).round(2)
        if "days_in_storage" in df:
            days = df["days_in_storage"].to_numpy(float)
            out["remaining_days"] = np.clip(life - days, 0, None).round(2)
            out = out.join(assess(df, quality_status(days, life)))
            out.loc[out["status"] == "Safety Hold", "remaining_days"] = 0.0
        out["input_warnings"] = self.input_warnings(df)
        return out

    def predict_shelf_life(self, records) -> np.ndarray:
        return np.asarray(self.model.predict(self._frame(records)), dtype=float)

    def predict(self, record: dict, days_in_storage: float = 0.0) -> Prediction:
        sl = float(self.predict_shelf_life(record)[0])
        warm = float(warm_hours(record["storage_temp_c"], days_in_storage, record["temp_abuse_hours"]))
        level = str(safety_level([record["product"]], [warm])[0])
        return Prediction(
            shelf_life_days=sl,
            days_in_storage=days_in_storage,
            remaining_days=0.0 if level == "discard" else max(sl - days_in_storage, 0.0),
            status=str(apply_safety(quality_status([days_in_storage], [sl]), [level])[0]),
            life_used_pct=min(100.0 * days_in_storage / sl, 999.0),
            low_days=sl / self.interval_factor,
            high_days=sl * self.interval_factor,
            safety=level,
            safety_note=safety_message(level, warm),
        )

    # -------------------------------------------------------------- what-if
    def temperature_curve(self, record: dict, temps: np.ndarray | None = None) -> pd.DataFrame:
        product = get_product(record["product"])
        if temps is None:
            lo, hi = product.temp_range_c
            temps = np.linspace(lo, hi, 40)
        rows = [{**record, "storage_temp_c": float(t)} for t in temps]
        return pd.DataFrame({"storage_temp_c": temps, "shelf_life_days": self.predict_shelf_life(rows)})

    def recommendations(self, record: dict) -> list[str]:
        """Actionable, quantified suggestions to extend shelf life."""
        base = float(self.predict_shelf_life(record)[0])
        product = get_product(record["product"])
        tips: list[tuple[float, str]] = []

        def gain(change: dict) -> float:
            return float(self.predict_shelf_life({**record, **change})[0]) - base

        target_t = (
            max(product.temp_range_c[0], min(product.ref_temp_c, 4.0))
            if product.ref_temp_c <= 12
            else product.temp_range_c[0] + 5
        )
        if record["storage_temp_c"] > target_t + 0.5:
            g = gain({"storage_temp_c": target_t})
            now = record["storage_temp_c"]
            tips.append((g, f"Store at {target_t:.0f} °C instead of {now:.0f} °C: **+{g:.1f} days**"))

        if record["temp_abuse_hours"] > 0:
            g = gain({"temp_abuse_hours": 0.0})
            tips.append((g, f"Eliminate the {record['temp_abuse_hours']:.0f} h cold-chain break: **+{g:.1f} days**"))

        best_pack = min(product.packaging, key=PACKAGING_FACTORS.__getitem__)
        if record["packaging"] != best_pack:
            g = gain({"packaging": best_pack})
            tips.append((g, f"Switch packaging from {record['packaging']} to {best_pack}: **+{g:.1f} days**"))

        if product.preservative_allowed and not record["preservative"]:
            g = gain({"preservative": 1})
            tips.append((g, f"Add a permitted preservative (e.g. sorbate/nisin): **+{g:.1f} days**"))

        if record["initial_microbial_load_log_cfu_g"] > product.n0_mean - 0.5:
            target = round(product.n0_mean - 0.5, 1)
            g = gain({"initial_microbial_load_log_cfu_g": target})
            tips.append((g, f"Improve GMP/hygiene to start at {target} log CFU/g: **+{g:.1f} days**"))

        tips = [t for t in tips if t[0] > 0.05]
        return [text for _, text in sorted(tips, key=lambda t: t[0], reverse=True)]
