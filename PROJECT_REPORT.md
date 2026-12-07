# PROJECT REPORT

## COVID-19 Trend Prediction (Healthcare Analytics)

**Subject:** Artificial Intelligence  
**Project Domain:** Healthcare Analytics / Time-Series Forecasting  
**Programming Language:** Python  
**Deep Learning Model:** Long Short-Term Memory (LSTM)

**Submitted by:** ______________________________  
**Department / College:** ________________________  
**Semester / Roll No.:** _________________________  
**Submitted to:** _______________________________  
**Submission Date:** _____________________________

---

## 1. Abstract

The COVID-19 Trend Prediction project demonstrates the use of Artificial Intelligence and deep learning for time-series forecasting. The system analyses historical daily COVID-19 case counts, prepares the data, and trains a Long Short-Term Memory (LSTM) neural network to learn temporal patterns. It then predicts the next 30 days of the seven-day average of daily new cases and displays the projected trend using a graph. The project also evaluates the model on a chronological test set using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE). It is designed as an educational prototype and depends on the quality of the input dataset.

## 2. Introduction

Pandemic case counts change over time. They may rise or fall because of reporting patterns, public behaviour, vaccination, new variants, testing availability, and public-health measures. Time-series analysis helps study these changes. Traditional methods can have difficulty learning complex patterns over long periods. LSTM networks are a type of recurrent neural network designed to learn information from sequential data. This project applies an LSTM model to historical COVID-19 case counts and creates a 30-day trend projection.

## 3. Problem Statement

It can be difficult to understand the direction of an outbreak by looking only at individual daily case reports. A system is needed to organize historical case data, learn sequential patterns, and generate a visual forecast that can support educational analysis and further research.

## 4. Objectives

- Collect and prepare historical daily COVID-19 case-count data.
- Convert the data into a time-series format suitable for deep learning.
- Train an LSTM network on previous observations.
- Evaluate model performance using a chronological test period.
- Forecast the next 30 days.
- Visualize historical and forecast trends in a clear line chart.

## 5. Scope

The prototype focuses on one selected country or region at a time. It uses daily case counts and a seven-day rolling average. The software can accept a CSV dataset and can be extended with additional features such as vaccination, testing, mobility, age groups, and hospitalization data. It is not a clinical system or an official disease-surveillance platform.

## 6. Tools and Technologies

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Building and training the LSTM neural network |
| Pandas | Reading and cleaning CSV time-series data |
| NumPy | Numerical calculations |
| scikit-learn | Scaling data and calculating evaluation metrics |
| Matplotlib | Saving forecast and training-loss charts |
| Streamlit | Building an interactive dashboard |
| Plotly | Interactive data visualization |

## 7. Proposed System

The input is a CSV file containing a date and a daily case count. The program validates the input, handles missing dates, smooths the sequence using a seven-day rolling average, and applies a logarithmic transformation and scaling. A sliding window of the previous 28 days is used as the input sequence for the LSTM. The trained model predicts the next point. For a 30-day forecast, predictions are generated recursively. Finally, the system exports a CSV file and a trend graph.

## 8. System Architecture

```text
Historical COVID-19 CSV
          |
          v
   Data Validation
          |
          v
 Cleaning and Daily Index
          |
          v
  7-Day Rolling Average
          |
          v
 Log Transform + Scaling
          |
          v
  28-Day Input Sequences
          |
          v
      LSTM Model
          |
          v
   Model Evaluation
          |
          v
  Recursive 30-Day Forecast
          |
          v
 Forecast CSV + Trend Chart
          |
          v
    Streamlit Dashboard
```

## 9. LSTM Model Description

Long Short-Term Memory (LSTM) is a recurrent neural network architecture designed to learn dependencies in sequential data. It uses gates to control what information is kept, updated, or output from its memory state. In this project, the network receives a sequence of 28 time steps, where each time step contains one feature: the transformed seven-day average case count. The model uses two LSTM layers followed by dropout and a fully connected output layer to predict the next time step.

**Main configuration:**

- Input features: 1
- Lookback window: 28 days
- Hidden units: 48
- LSTM layers: 2
- Dropout: 0.15
- Optimizer: Adam
- Loss function: Mean Squared Error
- Maximum epochs: 18 by default, with early stopping
- Forecast horizon: 30 days

## 10. Data Preprocessing

The system converts the date field into a datetime value and sorts the observations. Duplicate dates are combined. Missing calendar days are added and interpolated. Negative daily values caused by reporting corrections are treated as missing and interpolated. A seven-day rolling average is calculated to reduce weekly reporting variation. The model uses `log1p` transformation to reduce the influence of unusually large peaks. The scaler is fitted only on the training period to avoid information leakage.

**Dataset note:** The included CSV is synthetic demonstration data and must not be described as actual COVID-19 surveillance data. For a real-data experiment, use a documented public dataset, record the download date and source, and check the original dataset's licensing and caveats.

## 11. Training and Evaluation

The time series is divided in date order: 70% training, 15% validation, and 15% testing. This avoids randomly mixing future observations into the training data. Early stopping monitors validation loss. The final model is evaluated on one-step-ahead predictions for the held-out test period. The system calculates:

- **MAE:** average absolute difference between actual and predicted values.
- **RMSE:** square root of the average squared prediction error; it gives greater weight to large errors.
- **Baseline MAE:** MAE from a simple seven-day seasonal-naive forecast for comparison.

The 30-day forecast is generated recursively. Each model prediction is appended to the input sequence and used to predict the next day.

**Included synthetic demo evaluation:** The executed demo run produced an LSTM test MAE of 93.27 cases, an LSTM test RMSE of 99.56 cases, and a seven-day seasonal-naive baseline MAE of 51.77 cases. The baseline performed better in this particular demo run. This is an important result: a deep-learning model should not be assumed to outperform a simpler method without evidence. These figures come from synthetic data and do not measure real-world COVID-19 forecasting accuracy.

## 12. Expected Output

The program generates:

1. A line chart of recent historical seven-day average cases and the projected next 30 days.
2. A CSV containing each forecast date and predicted seven-day average case count.
3. A JSON file containing evaluation metrics and model-run details.
4. A training-loss chart comparing training and validation loss.
5. A saved model checkpoint.

The output represents an estimate from the trained model. The forecast must be interpreted with uncertainty and must not be treated as a guaranteed future case count.

## 13. Advantages

- Uses a deep-learning model designed for sequential data.
- Automates time-series preprocessing and forecast generation.
- Uses a chronological validation and test split.
- Produces an easy-to-understand trend visualization.
- Supports new CSV files and can be extended to other regions.

## 14. Limitations

- Case reporting can be delayed, incomplete, or revised.
- Historical case counts alone cannot explain every factor that affects an outbreak.
- Recursive forecasting can accumulate errors over a longer horizon.
- A model trained on one region may not work well in another region.
- Synthetic demo data is only for software demonstration and cannot validate epidemiological accuracy.

## 15. Future Enhancements

- Add vaccination, testing, hospitalization, mobility, and variant information.
- Compare LSTM with GRU, ARIMA, Prophet, and other forecasting methods.
- Add prediction intervals and uncertainty visualization.
- Support multiple countries and state-level datasets.
- Add automated dataset refresh and model monitoring.
- Deploy the dashboard to a cloud platform after validation and review.

## 16. Conclusion

The COVID-19 Trend Prediction project demonstrates an end-to-end Artificial Intelligence workflow for time-series forecasting. It combines data preparation, an LSTM neural network, model evaluation, recursive forecasting, and visualization. The 30-day projection makes the learned trend easier to inspect. The project can be extended with more public-health variables and better uncertainty analysis. Its predictions are experimental and should not be used as a substitute for official public-health reporting or expert decisions.

## 17. References

1. Our World in Data, COVID-19 data documentation: https://docs.owid.io/projects/etl/api/covid/
2. PyTorch documentation: https://pytorch.org/docs/stable/index.html
3. scikit-learn documentation: https://scikit-learn.org/stable/
4. Streamlit documentation: https://docs.streamlit.io/
5. Hochreiter, S. and Schmidhuber, J. (1997). “Long Short-Term Memory.” Neural Computation, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
