# Energy Consumption Forecasting with LSTM

## Overview
This project forecasts hourly energy consumption using LSTM networks built with TensorFlow/Keras.

## Dataset
- Source: PJM Hourly Energy Consumption (available on Kaggle)
- Place CSV in the `data/` folder as `energy_consumption.csv`

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place dataset in `data/`
3. Open `notebooks/Energy_Forecast_LSTM.ipynb` and run all cells

## Results
- MAE, RMSE, MAPE reported on test set
- Plots saved to `outputs/plots/`