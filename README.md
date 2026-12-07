# COVID-19 Trend Prediction — Healthcare Analytics

**Subject:** Artificial Intelligence  
**Model:** Long Short-Term Memory (LSTM) neural network  
**Language:** Python  
**Main deliverable:** A chart and CSV with the next 30 days of predicted COVID-19 case trends.

## 1. Project overview

This project demonstrates how an LSTM neural network can learn patterns from historical daily COVID-19 case counts and produce a 30-day forecast. It includes data cleaning, seven-day smoothing, chronological model evaluation, recursive forecasting, saved model weights, visualizations, and an interactive Streamlit dashboard.

> **Important data note:** `data/covid_demo.csv` contains **synthetic demonstration data**, not actual India or other public-health surveillance counts. It is included so the project can be tested immediately. Replace it with verified historical data before making any real-world interpretation.

## 2. Objectives

- Prepare daily COVID-19 case-count time-series data.
- Use a 28-day lookback window to train an LSTM model.
- Learn temporal patterns in the smoothed case-count sequence.
- Evaluate one-step-ahead predictions on a chronological holdout set.
- Forecast the next 30 days and export the results.
- Display historical and forecast trends in charts and a dashboard.

## 3. Technology stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10+ |
| Deep learning | PyTorch LSTM |
| Data processing | Pandas, NumPy |
| Preprocessing and evaluation | scikit-learn |
| Static charts | Matplotlib |
| Interactive dashboard | Streamlit, Plotly |
| Data format | CSV |

## 4. Project structure

```text
covid_trend_prediction/
├── app.py                     # Streamlit dashboard
├── train.py                   # Command-line training script
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and usage guide
├── PROJECT_REPORT.md          # Academic project report
├── PRESENTATION_OUTLINE.md    # 8-slide presentation outline
├── data/
│   └── covid_demo.csv         # Synthetic demonstration data
├── src/
│   ├── __init__.py
│   ├── data_utils.py           # CSV validation and preprocessing
│   ├── model.py                # LSTM architecture and sequences
│   └── pipeline.py             # Training, evaluation and forecasting
├── models/
│   └── covid_lstm_model.pt     # Saved trained model (created after training)
├── artifacts/
│   ├── cleaned_history.csv
│   ├── forecast_30_days.csv
│   ├── metrics.json
│   ├── forecast_plot.png
│   └── training_loss.png
└── tests/
    └── test_data_utils.py
```

## 5. Installation

Open the project folder in VS Code or a terminal.

### Windows

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation can vary by operating system and GPU. If the `torch` installation in `requirements.txt` does not work for your computer, use the official PyTorch installation selector: https://pytorch.org/get-started/locally/ . A CPU-only installation is sufficient for this project.

## 6. Run the project

### Step A — Train the LSTM and create a 30-day forecast

```bash
python train.py
```

The default command uses the included synthetic demo dataset. It trains the model, evaluates it, saves the model weights, and creates the output files in `artifacts/`.

Useful options:

```bash
python train.py --data data/covid_demo.csv --lookback 28 --horizon 30 --epochs 18
```

For a multi-country CSV containing a `location` column:

```bash
python train.py --data data/covid_cases.csv --country India
```

### Step B — Open the dashboard

```bash
streamlit run app.py
```

The dashboard lets you train the demo model or upload a CSV, view evaluation metrics, inspect the trend chart, and download the 30-day forecast.

## 7. Input CSV format

The simplest accepted format is:

```csv
date,new_cases
2020-01-01,12
2020-01-02,15
2020-01-03,18
```

For multiple countries, add a `location` column:

```csv
date,location,new_cases
2020-01-01,India,12
2020-01-02,India,15
2020-01-01,France,25
2020-01-02,France,27
```

The loader also accepts cumulative columns such as `total_cases` and derives daily counts by differencing them. If a file contains multiple locations, specify one with `--country` in the command-line version. The dashboard's upload flow is intended for a single location per uploaded file.

## 8. Use real historical data

A suitable public source is the **Our World in Data COVID-19 dataset**. Its current documentation points users to the OWID data catalog, including the Cases and Deaths dataset. The older `owid/covid-19-data` GitHub repository was archived and its data stopped updating on 19 August 2024, so use the catalog rather than relying on the old GitHub CSV for updated data.

- OWID COVID-19 documentation: https://docs.owid.io/projects/etl/api/covid/
- Cases and Deaths CSV: https://catalog.ourworldindata.org/garden/covid/latest/cases_deaths/cases_deaths.csv
- Dataset overview and caveats: https://github.com/owid/covid-19-data

Download the Cases and Deaths CSV, inspect its column names, and prepare a file containing `date`, `new_cases`, and optionally `location`. Then run:

```bash
python train.py --data data/covid_cases.csv --country India
```

The exact columns in upstream datasets can change, so check the downloaded CSV before training. The project expects the field names described above or the supported aliases in `src/data_utils.py`.

## 9. Methodology

1. **Load data:** Read date and daily case-count columns from a CSV.
2. **Clean data:** Parse dates, aggregate duplicate dates, create a continuous daily index, interpolate missing dates, and handle negative reporting corrections.
3. **Smooth data:** Calculate a seven-day rolling average to reduce day-of-week reporting noise.
4. **Transform:** Apply `log1p` to reduce the effect of very large outbreak peaks. Fit MinMax scaling on the training period only.
5. **Create sequences:** Use the previous 28 days to predict the next value.
6. **Split chronologically:** Use the earliest 70% for training, the next 15% for validation, and the final 15% for testing. No random time-series shuffle is used for the split.
7. **Train:** Fit a two-layer LSTM with Adam optimizer, gradient clipping, and early stopping.
8. **Evaluate:** Report MAE and RMSE on one-step-ahead test predictions and compare MAE with a seven-day seasonal-naive baseline.
9. **Forecast:** Iteratively feed predictions into the model to forecast 30 future days.
10. **Visualize:** Plot the recent historical seven-day average and the forecast line.

## 10. Output files

| File | Description |
|---|---|
| `artifacts/forecast_plot.png` | Historical and projected 30-day trend line |
| `artifacts/forecast_30_days.csv` | Date and forecast values for each future day |
| `artifacts/cleaned_history.csv` | Cleaned daily data and seven-day average |
| `artifacts/metrics.json` | Test MAE, RMSE, baseline MAE, dates, and run settings |
| `artifacts/training_loss.png` | Training and validation loss chart |
| `models/covid_lstm_model.pt` | Saved PyTorch model checkpoint |

The forecast column is `predicted_7day_avg_cases`: it represents the predicted **seven-day average of daily new cases**, not a cumulative case total.

### Example demo evaluation

The included run (synthetic demonstration data ending 6 December 2026, CPU) produced an LSTM test MAE of **93.27 cases** and a seven-day seasonal-naive baseline MAE of **51.77 cases**. In this run, the simple baseline performed better. This is intentionally shown rather than hidden: model selection should be based on held-out evaluation, and the LSTM needs further tuning or additional explanatory features before it can be considered the better forecasting method. These values are software-demonstration metrics, not real-world COVID-19 accuracy.

## 11. Limitations

- Forecast quality depends on the accuracy and completeness of the input data.
- Reporting changes, testing levels, variants, vaccination, policy changes, and human behaviour can alter case trends.
- Recursive multi-step forecasts accumulate error and become less certain farther into the future.
- The model uses case counts only; it does not include mobility, vaccination, variant, weather, or healthcare-capacity features.
- Demonstration metrics from the synthetic dataset are software checks, not evidence of real-world predictive accuracy.
- This is an academic prototype and must not be used for diagnosis, treatment, or public-health decisions.

## 12. Run tests

```bash
pip install pytest
pytest -q
```

## 13. Author customization

Update the author, institution, department, course, and submission date in `PROJECT_REPORT.md` before submitting. Add your own screenshots from the Streamlit dashboard after running the project on your selected dataset.
