from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import ROOT, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an LSTM model and forecast COVID-19 cases for 30 days.")
    parser.add_argument("--data", default=str(ROOT / "data" / "covid_demo.csv"), help="CSV containing date and new_cases columns")
    parser.add_argument("--country", default=None, help="Location name when the CSV contains multiple locations")
    parser.add_argument("--lookback", type=int, default=28, help="Number of previous days used for each prediction")
    parser.add_argument("--horizon", type=int, default=30, help="Number of future days to forecast")
    parser.add_argument("--epochs", type=int, default=18, help="Maximum training epochs; early stopping may stop sooner")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    args = parser.parse_args()

    if args.lookback < 7 or args.horizon < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("lookback must be at least 7; horizon, epochs and batch-size must be positive.")

    result = run_pipeline(
        data_path=Path(args.data), country=args.country, lookback=args.lookback,
        horizon=args.horizon, epochs=args.epochs, batch_size=args.batch_size,
        output_dir=args.output_dir, model_dir=args.model_dir,
    )
    print("\nTraining and forecasting completed successfully.")
    print(f"Location: {result['metrics']['location']}")
    print(f"Test MAE: {result['metrics']['test_mae_cases']:,.2f} cases")
    print(f"Test RMSE: {result['metrics']['test_rmse_cases']:,.2f} cases")
    print(f"Forecast CSV: {Path(args.output_dir) / 'forecast_30_days.csv'}")
    print(f"Forecast chart: {result['plot_path']}")


if __name__ == "__main__":
    main()
