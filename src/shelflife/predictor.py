"""High-level inference API used by the CLI and the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .products import PACKAGING_FACTORS, get_product
from .simulate import FEATURE_COLUMNS, quality_status

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "shelf_life_model.joblib"


@dataclass
class Prediction:
    shelf_life_days: float
    days_in_storage: float
    remaining_days: float
    status: str
    life_used_pct: float


class ShelfLifePredictor:
    """Wraps the trained pipeline with food-tech helpers (what-if, advice)."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name: str = bundle.get("model_name", "model")
        self.metrics: dict = bundle.get("metrics", {})

    # ------------------------------------------------------------------ core
    @staticmethod
    def _frame(records: dict | list[dict] | pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame([records]) if isinstance(records, dict) else pd.DataFrame(records)
        if "category" not in df or df["category"].isna().any():
            df["category"] = df["product"].map(lambda p: get_product(p).category)
        missing = [c for c in FEATURE_COLUMNS if c not in df]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        return df[FEATURE_COLUMNS]

    def predict_shelf_life(self, records) -> np.ndarray:
        return np.asarray(self.model.predict(self._frame(records)), dtype=float)

    def predict(self, record: dict, days_in_storage: float = 0.0) -> Prediction:
        sl = float(self.predict_shelf_life(record)[0])
        return Prediction(
            shelf_life_days=sl,
            days_in_storage=days_in_storage,
            remaining_days=max(sl - days_in_storage, 0.0),
            status=str(quality_status([days_in_storage], [sl])[0]),
            life_used_pct=min(100.0 * days_in_storage / sl, 999.0),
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
