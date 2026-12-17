"""Consistent, report-ready figures (static PNGs for the README)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS = {"Fresh": "#0aac23", "Consume Soon": "#fbb315", "Spoiled": "#dc3c3d"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def model_comparison(df: pd.DataFrame, path: Path) -> Path:
    d = df.sort_values("mae_days", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [SERIES[0] if i == 0 else "#b6d5f8" for i in range(len(d))]
    ax.barh(d["model"], d["mae_days"], color=colors, height=0.55)
    for y, v in enumerate(d["mae_days"]):
        ax.text(v + d["mae_days"].max() * 0.01, y, f"{v:.2f} d", va="center", color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cross-validated MAE (days, lower is better)")
    ax.set_title("Model comparison (5-fold CV)")
    return _save(fig, path)


def predicted_vs_actual(y_true, y_pred, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(y_true, y_pred, s=10, alpha=0.35, color=SERIES[0], edgecolors="none")
    lim = [0.2, max(np.max(y_true), np.max(y_pred)) * 1.1]
    ax.plot(lim, lim, color=INK_2, lw=1, ls="--", label="Perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual shelf life (days)")
    ax.set_ylabel("Predicted shelf life (days)")
    ax.set_title("Predicted vs actual (hold-out test set)")
    ax.legend(loc="upper left")
    return _save(fig, path)


def error_by_product(per_product: pd.DataFrame, path: Path) -> Path:
    d = per_product.sort_values("mape_pct")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(d.index, d["mape_pct"], color=SERIES[0], height=0.55)
    for y, (v, mae) in enumerate(zip(d["mape_pct"], d["mae_days"], strict=True)):
        ax.text(v + 0.15, y, f"{v:.1f}%  (±{mae:.2f} d)", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d["mape_pct"].max() * 1.35)
    ax.set_xlabel("Mean absolute % error on test set")
    ax.set_title("Error by product")
    return _save(fig, path)


FEATURE_LABELS = {
    "storage_temp_c": "Storage temperature",
    "product": "Product type",
    "ph": "pH",
    "initial_microbial_load_log_cfu_g": "Initial microbial load",
    "packaging": "Packaging",
    "water_activity": "Water activity (aw)",
    "temp_abuse_hours": "Cold-chain abuse (hours)",
    "preservative": "Preservative",
    "relative_humidity_pct": "Relative humidity",
    "category": "Category",
}


def feature_importance(imp: pd.Series, path: Path) -> Path:
    d = imp[imp > 0.01].rename(index=lambda k: FEATURE_LABELS.get(k, k)).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(d.index, d.values, color=SERIES[0], height=0.55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Permutation importance (increase in MAE, days)")
    ax.set_title("What drives shelf life?")
    return _save(fig, path)


def temperature_curves(curves: dict[str, pd.DataFrame], path: Path) -> Path:
    """curves: product -> frame with storage_temp_c, model, kinetic columns."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    for i, (name, c) in enumerate(curves.items()):
        color = SERIES[i % len(SERIES)]
        ax.plot(c["storage_temp_c"], c["kinetic"], color=color, lw=1, ls=":", alpha=0.9)
        ax.plot(c["storage_temp_c"], c["model"], color=color, lw=2)
        ends.append([name, c["storage_temp_c"].iloc[-1], np.log10(c["model"].iloc[-1])])
    # simple label de-collision in log space
    ends.sort(key=lambda e: e[2])
    for k in range(1, len(ends)):
        ends[k][2] = max(ends[k][2], ends[k - 1][2] + 0.075)
    for name, x, ly in ends:
        ax.annotate(name, (x, 10**ly), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xlabel("Storage temperature (°C)")
    ax.set_ylabel("Shelf life (days, log scale)")
    ax.set_title("Temperature sensitivity: model (solid) vs kinetic ground truth (dotted)")
    ax.set_xlim(right=ax.get_xlim()[1] + 6)
    return _save(fig, path)


def status_confusion(cm: np.ndarray, labels: list[str], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{norm[i, j]:.0%}",
                ha="center",
                va="center",
                color="white" if norm[i, j] > 0.6 else INK,
                fontsize=9,
            )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.set_xlabel("Predicted status")
    ax.set_ylabel("True status")
    ax.set_title("Quality status (test set)")
    return _save(fig, path)
