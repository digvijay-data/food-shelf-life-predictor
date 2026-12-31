"""Streamlit demo: Food Quality & Shelf-Life Predictor.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shelflife.logger import evaluate_trace  # noqa: E402
from shelflife.predictor import ShelfLifePredictor  # noqa: E402
from shelflife.products import PRODUCT_NAMES, get_product  # noqa: E402
from shelflife.simulate import FEATURE_COLUMNS  # noqa: E402

STATUS_STYLE = {
    "Fresh": ("#0aac23", "✅", "Less than half the predicted shelf life is used."),
    "Consume Soon": ("#d28e05", "⚠️", "More than half the shelf life is used. Prioritise for sale / use."),
    "Spoiled": ("#dc3c3d", "⛔", "Predicted beyond end of shelf life. Do not sell or consume."),
    "Safety Hold": (
        "#dc3c3d",
        "⛔",
        "Too long at warm temperature. Hold the batch whatever the estimate says.",
    ),
}
FOODKEEPER = pd.read_csv(ROOT / "data" / "foodkeeper_reference.csv").set_index("product")
BLUE, INK_2 = "#257de0", "#666666"

st.set_page_config(page_title="Food Shelf-Life Predictor", page_icon="🥛", layout="wide")


@st.cache_resource
def load_predictor() -> ShelfLifePredictor:
    try:
        return ShelfLifePredictor()
    except Exception:  # missing file or a model saved with another scikit-learn version
        from shelflife.train import main as train

        with st.spinner("Training the model for this environment (~30 s) ..."):
            train()
        return ShelfLifePredictor()


predictor = load_predictor()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Batch details")
product_name = st.sidebar.selectbox("Product", PRODUCT_NAMES, index=PRODUCT_NAMES.index("Paneer"))
p = get_product(product_name)
lo, hi = p.temp_range_c
default_t = float(min(max(p.ref_temp_c, lo), hi))

storage_temp = st.sidebar.slider("Storage temperature (°C)", float(lo), float(hi), default_t, 0.5)
days_in_storage = st.sidebar.number_input("Days already in storage", 0.0, 120.0, 1.0, 0.5)
packaging = st.sidebar.selectbox("Packaging", p.packaging)
preservative = st.sidebar.checkbox(
    "Preservative added",
    value=False,
    disabled=not p.preservative_allowed,
    help=None if p.preservative_allowed else "Not typical for this product",
)
abuse = st.sidebar.slider("Cold-chain break at ~25 °C (hours)", 0.0, 48.0, 0.0, 0.5)

with st.sidebar.expander("Lab / process parameters", expanded=False):
    ph = st.slider("pH", round(p.ph_mean - 4 * p.ph_sd, 2), round(p.ph_mean + 4 * p.ph_sd, 2), p.ph_mean, 0.01)
    aw = st.slider(
        "Water activity (aw)",
        round(max(p.aw_min + 0.01, p.aw_mean - 4 * p.aw_sd), 3),
        0.999,
        p.aw_mean,
        0.001,
        format="%.3f",
    )
    n0 = st.slider("Initial microbial load (log CFU/g)", 0.5, p.spoilage_log - 0.5, p.n0_mean, 0.1)
    rh = st.slider("Relative humidity (%)", 35, 98, 75)

record = dict(
    product=product_name,
    category=p.category,
    storage_temp_c=storage_temp,
    relative_humidity_pct=rh,
    ph=ph,
    water_activity=aw,
    initial_microbial_load_log_cfu_g=n0,
    packaging=packaging,
    preservative=int(preservative),
    temp_abuse_hours=abuse,
)

# ---------------------------------------------------------------- header
st.title("🥛 Food Quality & Shelf-Life Predictor")
st.caption(
    "Predicts how many days a batch stays acceptable under its storage conditions, "
    "using a gradient-boosting model trained on predictive-microbiology kinetics."
)

tab_predict, tab_logger, tab_batch, tab_model = st.tabs(
    ["🔮 Predict", "🌡️ Temperature logger", "📦 Batch upload", "📊 Model performance"]
)


def status_banner(status: str, note: str | None = None) -> None:
    color, icon, advice = STATUS_STYLE[status]
    st.markdown(
        f"<div style='padding:0.8rem 1rem;border-radius:8px;border-left:6px solid {color};"
        f"background:rgba(0,0,0,0.03)'><b>{icon} {status}</b>: {note or advice}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- predict
with tab_predict:
    out = predictor.predict(record, days_in_storage)

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Predicted shelf life",
        f"{out.shelf_life_days:.1f} days",
        f"90% range {out.low_days:.1f} to {out.high_days:.1f}",
        delta_color="off",
    )
    c2.metric("Remaining", f"{out.remaining_days:.1f} days")
    c3.metric("Shelf life used", f"{min(out.life_used_pct, 100):.0f}%")
    status_banner(out.status, out.safety_note)
    st.progress(min(out.life_used_pct / 100, 1.0))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What if the temperature changes?")
        curve = predictor.temperature_curve(record)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=curve["storage_temp_c"],
                y=curve["shelf_life_days"],
                mode="lines",
                line=dict(color=BLUE, width=2),
                name="Predicted shelf life",
                hovertemplate="%{x:.1f} °C → %{y:.1f} days<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[storage_temp],
                y=[out.shelf_life_days],
                mode="markers",
                marker=dict(size=11, color=BLUE, line=dict(color="white", width=2)),
                name="This batch",
                hovertemplate="This batch: %{y:.1f} days<extra></extra>",
            )
        )
        fig.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            xaxis_title="Storage temperature (°C)",
            yaxis_title="Shelf life (days)",
            plot_bgcolor="white",
            hovermode="x unified",
        )
        fig.update_xaxes(gridcolor="#eee")
        fig.update_yaxes(gridcolor="#eee", type="log", tickvals=[0.25, 0.5, 1, 2, 5, 10, 20, 50, 100])
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("How to extend shelf life")
        tips = predictor.recommendations(record)
        if tips:
            for t in tips:
                st.markdown(f"- {t}")
        else:
            st.success("Storage is already close to optimal for this product.")
        st.caption(
            f"Product notes: {p.notes}. Reference: ~{p.ref_shelf_life_days:g} days at "
            f"{p.ref_temp_c:g} °C in an air pack."
        )
        if product_name in FOODKEEPER.index:
            fk = FOODKEEPER.loc[product_name]
            span = f"{fk.days_min}" if fk.days_min == fk.days_max else f"{fk.days_min} to {fk.days_max}"
            st.caption(
                f"USDA FoodKeeper advice for home storage ({fk.foodkeeper_entry}, {fk.storage}): **{span} days**. "
                "Follow the shorter figure for food served to consumers."
            )

# ---------------------------------------------------------------- logger
with tab_logger:
    st.write(
        "Upload a data-logger export with the columns `hours` and `temp_c`. The app adds up how much shelf life "
        f"**{product_name}** lost at each logged temperature, using the batch details on the left."
    )
    sample_trace = pd.read_csv(ROOT / "data" / "sample_logger.csv")
    st.download_button("Download sample trace", sample_trace.to_csv(index=False), "sample_logger.csv", "text/csv")
    trace_file = st.file_uploader("Logger file", type="csv")
    future_t = st.slider("Storage temperature from now on (°C)", float(lo), float(hi), default_t, 0.5)
    try:
        res = evaluate_trace(record, pd.read_csv(trace_file) if trace_file else sample_trace, future_t)
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Shelf life used", f"{min(res.life_used_pct, 100):.0f}%")
        t2.metric("Left from now on", f"{0 if res.safety == 'discard' else res.remaining_days:.1f} days")
        t3.metric("Time above 8 °C", f"{res.warm_hours:.1f} h")
        t4.metric("Same as constant", f"{res.equivalent_temp_c:.1f} °C", help="Constant temperature with equal loss")
        status_banner(res.status, res.safety_note)
        tl = res.timeline
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tl["hours"], y=tl["temp_c"], mode="lines", line=dict(color=BLUE, width=2)))
        fig.add_hline(y=8, line=dict(color="#dc3c3d", dash="dash", width=1), annotation_text="8 °C limit")
        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="white",
            xaxis_title="Hours",
            yaxis_title="Logged temperature (°C)",
        )
        fig.update_xaxes(gridcolor="#eee")
        fig.update_yaxes(gridcolor="#eee")
        st.plotly_chart(fig, width="stretch")
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with these columns (plus optional `days_in_storage`):")
    st.code(", ".join(c for c in FEATURE_COLUMNS if c != "category"), language=None, wrap_lines=True)
    sample = pd.read_csv(ROOT / "data" / "sample_batches.csv")
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample_batches.csv", "text/csv")
    upload = st.file_uploader("Batch file", type="csv")
    df = pd.read_csv(upload) if upload else sample
    try:
        df = predictor.score_batches(df)
        first = ["batch_id", "product", "predicted_shelf_life_days", "remaining_days", "status", "input_warnings"]
        first = [c for c in first if c in df]
        df = df[first + [c for c in df.columns if c not in first]]
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")
    except (ValueError, KeyError) as exc:
        st.error(f"Could not score this file: {exc}")

# ---------------------------------------------------------------- model
with tab_model:
    m = predictor.metrics
    if m:
        reg = m["test_regression"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("R²", f"{reg['r2']:.3f}")
        k2.metric("MAE", f"{reg['mae_days']:.2f} days")
        k3.metric("Within ±20%", f"{reg['within_20pct']:.0f}%")
        k4.metric("Status accuracy", f"{m['test_quality_status']['accuracy']:.0%}")
        st.caption(
            f"Model: {m['best_model']} · {m['dataset']['test_rows']:,} held-out batches · "
            f"{m['improvement_vs_baseline_pct']}% lower error than a per-product 'label' baseline"
        )
    fig_dir = ROOT / "reports" / "figures"
    g1, g2 = st.columns(2)
    for col, name in zip(
        (g1, g2, g1, g2),
        ("predicted_vs_actual", "model_comparison", "feature_importance", "error_by_product"),
        strict=True,
    ):
        f = fig_dir / f"{name}.png"
        if f.exists():
            col.image(str(f), width="stretch")
