from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import ROOT, run_pipeline

st.set_page_config(page_title="COVID-19 Trend Predictor", page_icon="📈", layout="wide")
st.title("📈 COVID-19 Trend Prediction")
st.caption("Healthcare analytics • LSTM time-series forecasting • 30-day projection")
st.warning(
    "Educational research prototype only. Forecasts are estimates from historical reported cases; "
    "they are not clinical guidance, official surveillance figures, or a substitute for public-health analysis."
)

with st.sidebar:
    st.header("Model settings")
    lookback = st.slider("Lookback window (days)", min_value=14, max_value=60, value=28)
    horizon = st.slider("Forecast horizon (days)", min_value=7, max_value=30, value=30)
    epochs = st.slider("Maximum training epochs", min_value=5, max_value=40, value=18)
    uploaded = st.file_uploader("Upload your own CSV", type=["csv"], help="Required: date and new_cases. Optional: location.")
    st.caption("Demo mode uses the included synthetic dataset. Replace it with verified historical data for meaningful analysis.")

if uploaded is not None:
    st.info(f"Uploaded dataset: {uploaded.name}")
    run_data_path = ROOT / "data" / "streamlit_upload.csv"
    run_data_path.parent.mkdir(parents=True, exist_ok=True)
    run_data_path.write_bytes(uploaded.getvalue())
else:
    run_data_path = ROOT / "data" / "covid_demo.csv"

if st.button("Train LSTM and generate forecast", type="primary", use_container_width=True):
    try:
        with st.spinner("Preparing data, training the LSTM, and forecasting..."):
            result = run_pipeline(
                data_path=run_data_path,
                lookback=lookback,
                horizon=horizon,
                epochs=epochs,
                output_dir=ROOT / "artifacts",
                model_dir=ROOT / "models",
            )
        st.session_state["pipeline_complete"] = True
        st.success(f"Forecast created for {result['metrics']['location']}.")
    except Exception as exc:
        st.error(f"Could not create forecast: {exc}")

metrics_path = ROOT / "artifacts" / "metrics.json"
history_path = ROOT / "artifacts" / "cleaned_history.csv"
forecast_path = ROOT / "artifacts" / "forecast_30_days.csv"

if metrics_path.exists() and history_path.exists() and forecast_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = pd.read_csv(history_path, parse_dates=["date"])
    forecast = pd.read_csv(forecast_path, parse_dates=["date"])

    st.subheader(f"Forecast overview — {metrics['location']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Historical observations", f"{metrics['observations']:,} days")
    c2.metric("Test MAE", f"{metrics['test_mae_cases']:,.1f}")
    c3.metric("Test RMSE", f"{metrics['test_rmse_cases']:,.1f}")
    c4.metric("Forecast horizon", f"{metrics['forecast_days']} days")

    chart = go.Figure()
    recent = history.tail(180)
    chart.add_trace(go.Scatter(x=recent["date"], y=recent["cases_7day_avg"], name="Historical 7-day average", mode="lines"))
    chart.add_trace(go.Scatter(x=forecast["date"], y=forecast["predicted_7day_avg_cases"], name="LSTM forecast", mode="lines", line=dict(dash="dash")))
    chart.add_vline(x=history["date"].iloc[-1], line_dash="dot", annotation_text="Forecast starts")
    chart.update_layout(
        title="Historical trend and forecast",
        xaxis_title="Date",
        yaxis_title="7-day average of daily new cases",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520,
    )
    st.plotly_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("30-day forecast table")
        st.dataframe(forecast, use_container_width=True, hide_index=True, height=420)
        st.download_button(
            "Download forecast CSV",
            forecast.to_csv(index=False).encode("utf-8"),
            file_name="covid_30_day_forecast.csv",
            mime="text/csv",
        )
    with right:
        plot_path = ROOT / "artifacts" / "training_loss.png"
        if plot_path.exists():
            st.subheader("Training and validation loss")
            st.image(str(plot_path), use_container_width=True)
        st.subheader("Model evaluation")
        st.write(f"**7-day seasonal baseline MAE:** {metrics['baseline_7day_mae_cases']:,.1f} cases")
        st.write(f"**Compute device:** {metrics['device']}")
        st.write(f"**Last observed date:** {metrics['last_observed_date']}")
        st.caption(metrics["note"])
else:
    st.info("No trained model output found yet. Click **Train LSTM and generate forecast** to run the included demo dataset.")

st.divider()
st.caption("Reminder: report quality depends on the completeness, consistency, and representativeness of the selected case data.")
