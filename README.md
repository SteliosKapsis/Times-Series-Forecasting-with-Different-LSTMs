# Energy Demand Forecasting with LSTM Variants

Forecasts hourly electricity demand for the PJM East region (PJME) and compares four recurrent architectures on the same data. A companion to [Times-Series-Forecasting-with-XGBoost](https://github.com/SteliosKapsis/Times-Series-Forecasting-with-XGBoost), which tackles the same problem with gradient boosting.

**Stack:** Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, matplotlib

## Models compared

| Model | Description |
|---|---|
| LSTM | Single LSTM layer with dropout |
| Bidirectional LSTM | LSTM reading the sequence in both directions |
| Stacked LSTM | Two LSTM layers |
| Seq2Seq + Attention | Encoder–decoder LSTM with an attention layer, forecasting a 24-hour horizon |

Each model takes a one-week window (168 hours) of scaled demand as input. The Seq2Seq model is tuned with a grid search over learning rate, LSTM units and dropout. All models use early stopping and are scored with RMSE and MAE on the original scale.

## Running it

```bash
pip install -r requirements.txt
cp example_config.py config.py        # then set DATA_PATH to data/PJME_hourly.csv
python app.py                          # all four models
python app.py --models LSTM            # selected models only
python app.py --models "Bidirectional LSTM" "Seq2Seq+Attention"
```

Note: the Seq2Seq grid search (8 combinations) runs on every invocation, whichever models are selected.

Results go to `results/`: each model's architecture and metrics (RMSE, MAE) as JSON, its training history, and charts comparing validation loss, MAE and predictions across models, plus the attention weights of the Seq2Seq model.

## Data

`data/` holds the [PJM hourly energy consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) dataset (hourly load in MW for several US grid regions). Only `PJME_hourly.csv` is used by default.
