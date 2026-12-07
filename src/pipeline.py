from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data_utils import load_case_series
from .model import LSTMForecaster, create_sequences

ROOT = Path(__file__).resolve().parents[1]


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def _to_case_counts(scaled_values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    log_values = scaler.inverse_transform(np.asarray(scaled_values).reshape(-1, 1)).ravel()
    return np.maximum(0.0, np.expm1(log_values))


def run_pipeline(
    data_path: str | Path,
    country: str | None = None,
    lookback: int = 28,
    horizon: int = 30,
    epochs: int = 18,
    batch_size: int = 32,
    output_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train, evaluate, forecast and save all project deliverables."""
    _set_seed(42)
    output_dir = Path(output_dir or ROOT / "artifacts")
    model_dir = Path(model_dir or ROOT / "models")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    history, location_name = load_case_series(data_path, country=country)
    smooth = history["cases_7day_avg"].to_numpy(dtype=np.float64)
    n = len(smooth)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    if train_end <= lookback or val_end <= train_end or n - val_end < 10:
        raise ValueError("Not enough observations for the selected lookback and chronological train/validation/test split.")

    # Log transform reduces the impact of very large outbreak peaks.
    log_values = np.log1p(smooth).reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(log_values[:train_end])  # Fit on training period only to avoid leakage.
    scaled = scaler.transform(log_values).astype(np.float32).ravel()

    X, y, target_indices = create_sequences(scaled, lookback)
    train_mask = target_indices < train_end
    val_mask = (target_indices >= train_end) & (target_indices < val_end)
    test_mask = target_indices >= val_end

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    test_indices = target_indices[test_mask]
    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError("The dataset does not provide enough windows for training, validation and testing.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(hidden_size=48, num_layers=2, dropout=0.15).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    X_val_tensor = torch.from_numpy(X_val).to(device)
    y_val_tensor = torch.from_numpy(y_val).to(device)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 1
    patience = 4
    stale_epochs = 0
    training_log: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_X)
            loss = loss_fn(predictions, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val_tensor), y_val_tensor).item())
        mean_train_loss = float(np.mean(train_losses))
        training_log.append({"epoch": epoch, "train_loss": mean_train_loss, "validation_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # One-step-ahead test predictions use observations available before each target date.
    with torch.no_grad():
        test_scaled_predictions = model(torch.from_numpy(X_test).to(device)).cpu().numpy().ravel()
    test_predictions = _to_case_counts(test_scaled_predictions, scaler)
    test_actual = _to_case_counts(y_test.ravel(), scaler)
    lstm_mae = float(mean_absolute_error(test_actual, test_predictions))
    lstm_rmse = float(np.sqrt(mean_squared_error(test_actual, test_predictions)))

    # Seven-day seasonal naive baseline provides a simple comparison point.
    baseline_scaled = np.array([scaled[idx - 7] if idx >= 7 else scaled[idx - 1] for idx in test_indices])
    baseline_predictions = _to_case_counts(baseline_scaled, scaler)
    baseline_mae = float(mean_absolute_error(test_actual, baseline_predictions))

    # Refit a production model on the complete available history after the
    # holdout evaluation. The test metrics above remain from the untouched
    # chronological test split; the final model now uses all observations.
    forecast_scaler = MinMaxScaler(feature_range=(0, 1))
    forecast_scaled = forecast_scaler.fit_transform(log_values).astype(np.float32).ravel()
    X_all, y_all, _ = create_sequences(forecast_scaled, lookback)
    final_model = LSTMForecaster(hidden_size=48, num_layers=2, dropout=0.15).to(device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=0.001)
    final_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all)),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    for _ in range(best_epoch):
        final_model.train()
        for batch_X, batch_y in final_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            final_optimizer.zero_grad(set_to_none=True)
            final_loss = loss_fn(final_model(batch_X), batch_y)
            final_loss.backward()
            nn.utils.clip_grad_norm_(final_model.parameters(), max_norm=1.0)
            final_optimizer.step()

    # Recursive multi-step forecast: each predicted point becomes the next input.
    rolling_window = forecast_scaled[-lookback:].astype(np.float32).copy()
    future_scaled: list[float] = []
    final_model.eval()
    with torch.no_grad():
        for _ in range(horizon):
            input_tensor = torch.from_numpy(rolling_window.reshape(1, lookback, 1)).to(device)
            next_value = float(final_model(input_tensor).item())
            next_value = float(np.clip(next_value, -0.25, 1.25))
            future_scaled.append(next_value)
            rolling_window = np.append(rolling_window[1:], np.float32(next_value))

    future_counts = _to_case_counts(np.asarray(future_scaled), forecast_scaler)
    last_date = pd.to_datetime(history["date"].iloc[-1])
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast = pd.DataFrame({
        "date": future_dates,
        "predicted_7day_avg_cases": np.rint(future_counts).astype(int),
    })

    # Persist the prepared time series, forecast, metrics and model checkpoint.
    history.to_csv(output_dir / "cleaned_history.csv", index=False)
    forecast.to_csv(output_dir / "forecast_30_days.csv", index=False)
    pd.DataFrame(training_log).to_csv(output_dir / "training_history.csv", index=False)

    metrics = {
        "location": location_name,
        "data_file": str(Path(data_path).name),
        "observations": int(n),
        "first_date": str(pd.to_datetime(history["date"].iloc[0]).date()),
        "last_observed_date": str(last_date.date()),
        "forecast_days": int(horizon),
        "lookback_days": int(lookback),
        "epochs_trained": len(training_log),
        "device": str(device),
        "test_mae_cases": round(lstm_mae, 2),
        "test_rmse_cases": round(lstm_rmse, 2),
        "baseline_7day_mae_cases": round(baseline_mae, 2),
        "note": "MAE/RMSE are one-step-ahead test metrics on the held-out final 15% of the time series. Forecasts are model estimates, not medical advice.",
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    checkpoint = {
        "model_state_dict": final_model.cpu().state_dict(),
        "lookback": lookback,
        "hidden_size": 48,
        "num_layers": 2,
        "dropout": 0.15,
        "scaler_min": forecast_scaler.min_.tolist(),
        "scaler_scale": forecast_scaler.scale_.tolist(),
        "location": location_name,
    }
    torch.save(checkpoint, model_dir / "covid_lstm_model.pt")

    _save_forecast_plot(history, forecast, location_name, output_dir / "forecast_plot.png")
    _save_training_plot(training_log, output_dir / "training_loss.png")
    return {"history": history, "forecast": forecast, "metrics": metrics, "plot_path": output_dir / "forecast_plot.png"}


def _save_forecast_plot(history: pd.DataFrame, forecast: pd.DataFrame, location: str, path: Path) -> None:
    recent = history.tail(180)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(recent["date"], recent["cases_7day_avg"], label="Historical 7-day average", linewidth=2)
    ax.plot(forecast["date"], forecast["predicted_7day_avg_cases"], label="30-day LSTM forecast", linewidth=2, linestyle="--")
    ax.axvline(pd.to_datetime(history["date"].iloc[-1]), color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"COVID-19 Case Trend Prediction — {location}", fontsize=15, weight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("7-day average of daily new cases")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_training_plot(log: list[dict[str, float]], path: Path) -> None:
    frame = pd.DataFrame(log)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(frame["epoch"], frame["train_loss"], label="Training loss", marker="o", markersize=3)
    ax.plot(frame["epoch"], frame["validation_loss"], label="Validation loss", marker="o", markersize=3)
    ax.set_title("LSTM Training Progress")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error (scaled values)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
