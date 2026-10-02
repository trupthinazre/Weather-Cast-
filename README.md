# 🌦️ WeatherCastDL: Temperature Forecasting Using LSTM

Forecasts temperature 1 hour and 24 hours ahead using LSTM networks trained on the
Jena Climate dataset (2009-2016), with a Streamlit app to explore the predictions.

## Results (test set)
| Task | Model | RMSE (°C) | MAE (°C) | R² |
|------|-------|-----------|----------|----|
| 1h ahead  | LSTM     | [ ] | [ ] | [ ] |
| 1h ahead  | Baseline | [ ] | [ ] | [ ] |
| 24h ahead | LSTM     | [ ] | [ ] | [ ] |
| 24h ahead | Baseline | [ ] | [ ] | [ ] |

## Method
- Cleaned sensor errors (-9999 wind values) and resampled 10-minute data to hourly
- Wind converted to x/y vectors; sine/cosine time-of-day and time-of-year features added
- Chronological 70/20/10 train/val/test split, scaler fit on train only
- 24-hour window → LSTM(64) → Dropout → LSTM(32) → Dropout → Dense(1)
- Compared against a persistence baseline

## Run it
1. Download `jena_climate_2009_2016.csv` (Kaggle: "Jena Climate 2009-2016") into this folder
2. `pip install -r requirements.txt`
3. Run `WeatherCastDL.ipynb` to reproduce the results
4. Launch the app: `streamlit run app.py`

## Files
- `WeatherCastDL.ipynb`: full pipeline, from EDA to evaluation
- `app.py`: Streamlit app (forecast, model performance, data explorer)
- `weathercast_*.keras`, `weathercast_scaler.pkl`, `weathercast_features.csv`: saved models, scaler, and processed data used by the app

## Limitations
Only 24 hours of history, a single location, and no comparison with other model types.
