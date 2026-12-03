import warnings
import logging
import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import lightgbm as lgb
import torch
from chronos import BaseChronosPipeline

from config_helper import get_db_config

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

DB_CONFIG = get_db_config(readonly=True)

# Lazy-load Chronos-Bolt once in memory to save RAM and startup time
_CHRONOS_PIPELINE = None

def get_chronos_pipeline():
    global _CHRONOS_PIPELINE
    if _CHRONOS_PIPELINE is None:
        print("Loading Chronos-Bolt Tiny foundation model into memory...")
        _CHRONOS_PIPELINE = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-bolt-tiny",
            device_map="cpu",
            torch_dtype=torch.float32,
        )
    return _CHRONOS_PIPELINE

def fetch_ticker_history(ticker: str) -> pd.DataFrame:
    """Fetches complete split-adjusted history with explicit float casting."""
    conn = psycopg2.connect(**DB_CONFIG)
    query = """
        SELECT t.timestamp, t.open_price, t.high_price, t.low_price, 
               t.close_price, t.volume, t.price_velocity
        FROM price_velocity_ticks t
        JOIN asset_metadata m ON t.asset_id = m.asset_id
        WHERE m.ticker = %s
        ORDER BY t.timestamp ASC;
    """
    try:
        df = pd.read_sql_query(query, conn, params=(ticker,))
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        for col in ["open_price", "high_price", "low_price", "close_price", "price_velocity"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(int)
        return df
    finally:
        conn.close()

# --- INDIVIDUAL MODEL RUNNERS ---

def _predict_arima(train_df: pd.DataFrame, steps: int) -> list:
    model = ARIMA(train_df["close_price"].values, order=(5, 1, 0)).fit()
    return [float(x) for x in model.forecast(steps=steps)]

def _predict_prophet(train_df: pd.DataFrame, steps: int) -> list:
    pdf = train_df[["timestamp", "close_price"]].rename(columns={"timestamp": "ds", "close_price": "y"})
    m = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    m.fit(pdf)
    future = m.make_future_dataframe(periods=steps, freq="D")
    forecast = m.predict(future)
    return [float(x) for x in forecast["yhat"].tail(steps).values]

def _predict_lightgbm(train_df: pd.DataFrame, steps: int) -> list:
    """Multivariate tree model utilizing close_price, volume, and price_velocity lags."""
    data = train_df[["close_price", "volume", "price_velocity"]].copy()
    lags = [1, 3, 5, 10]
    for lag in lags:
        data[f"close_lag_{lag}"] = data["close_price"].shift(lag)
        data[f"vel_lag_{lag}"] = data["price_velocity"].shift(lag)
        data[f"vol_lag_{lag}"] = data["volume"].shift(lag)
    data = data.dropna()

    feature_cols = [c for c in data.columns if "_lag_" in c]
    model = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1)
    model.fit(data[feature_cols], data["close_price"])

    preds = []
    curr = data[feature_cols].iloc[-1:].copy()
    for _ in range(steps):
        next_val = float(model.predict(curr)[0])
        preds.append(next_val)
        curr["close_lag_10"] = curr["close_lag_5"]
        curr["close_lag_5"] = curr["close_lag_3"]
        curr["close_lag_3"] = curr["close_lag_1"]
        curr["close_lag_1"] = next_val
    return preds

'''No improvement seen
def _predict_lightgbm(train_df: pd.DataFrame, steps: int) -> list:
    """
    Upgraded Multivariate LightGBM:
    - Uses normalized price_velocity, intraday range, rolling moving-average ratios, and relative volume.
    - Predicts daily percentage returns (allowing trend extrapolation) and reconstructs dollar prices.
    """
    data = train_df[["open_price", "high_price", "low_price", "close_price", "volume", "price_velocity"]].copy()

    # 1. Scale-invariant financial features from existing PostgreSQL columns
    data["norm_velocity"] = data["price_velocity"] / data["open_price"]
    data["intraday_range"] = (data["high_price"] - data["low_price"]) / data["open_price"]
    data["rel_volume"] = data["volume"] / (data["volume"].rolling(10).mean() + 1e-8)
    data["return_1d"] = data["close_price"].pct_change()

    # Lagged momentum & volatility signals
    for lag in (1, 3, 5, 10):
        data[f"ret_lag_{lag}"] = data["return_1d"].shift(lag)
        data[f"vel_lag_{lag}"] = data["norm_velocity"].shift(lag)
        data[f"range_lag_{lag}"] = data["intraday_range"].shift(lag)
        data[f"rvol_lag_{lag}"] = data["rel_volume"].shift(lag)

    # Moving average distance ratios (updated dynamically during recursion)
    data["ma5_ratio"] = data["close_price"] / data["close_price"].rolling(5).mean()
    data["ma20_ratio"] = data["close_price"] / data["close_price"].rolling(20).mean()

    # Target: Next day's percentage return
    data["target_return"] = data["return_1d"].shift(-1)
    train_clean = data.dropna()

    feature_cols = [
        c for c in train_clean.columns
        if "_lag_" in c or c in ["norm_velocity", "intraday_range", "rel_volume", "ma5_ratio", "ma20_ratio"]
    ]

    model = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample_for_bin=500,
        random_state=42,
        verbose=-1,
    )
    model.fit(train_clean[feature_cols], train_clean["target_return"])

    # 2. Recursive multi-step forecast updating price-derived ratios on every step
    close_history = list(data["close_price"].values[-25:])
    curr = data[feature_cols].iloc[-1:].copy()
    preds = []

    for _ in range(steps):
        pred_ret = float(model.predict(curr)[0])
        # Clip extreme daily swings to keep multi-month recursive rollouts realistic
        pred_ret = float(np.clip(pred_ret, -0.05, 0.05))

        next_price = close_history[-1] * (1.0 + pred_ret)
        preds.append(next_price)
        close_history.append(next_price)

        # Shift return lags forward and recompute moving-average ratios
        curr["ret_lag_10"] = curr["ret_lag_5"]
        curr["ret_lag_5"] = curr["ret_lag_3"]
        curr["ret_lag_3"] = curr["ret_lag_1"]
        curr["ret_lag_1"] = pred_ret
        curr["ma5_ratio"] = next_price / np.mean(close_history[-5:])
        curr["ma20_ratio"] = next_price / np.mean(close_history[-20:])

    return preds
'''


def _predict_chronos(train_df: pd.DataFrame, steps: int) -> list:
    """Zero-shot foundation model prediction (handles >64 steps via rolling chunks)."""
    pipeline = get_chronos_pipeline()
    context = list(train_df["close_price"].values[-512:])
    preds = []
    remaining = steps

    while remaining > 0:
        chunk = min(remaining, 64)
        ctx_tensor = torch.tensor([context[-512:]], dtype=torch.float32)
        
        # FIX: Pass ctx_tensor as the first positional argument instead of context=
        forecast = pipeline.predict(ctx_tensor, prediction_length=chunk)
        
        # Index 4 corresponds to the 0.5 median quantile
        median_pred = [float(x) for x in forecast[0, 4, :].numpy()]
        preds.extend(median_pred)
        context.extend(median_pred)
        remaining -= chunk

    return preds[:steps]

# --- TOURNAMENT ORCHESTRATOR ---

def run_full_tournament(ticker: str, forecast_days: int = 365, backtest_days: int = 30) -> dict:
    """
    1. Evaluates all 4 models on a 30-day walk-forward backtest (MAPE & RMSE).
    2. Retrains on full modern-regime data (post-2023) for a 12-month forecast.
    """
    full_df = fetch_ticker_history(ticker)
    if full_df.empty:
        raise ValueError(f"No historical records found for {ticker}")

    # Monthly medians for fast, clean 10-year chart rendering
    monthly_df = full_df.set_index("timestamp")[["close_price"]].resample("ME").median().reset_index()

    # Isolate modern regime (post-2023) to prevent multi-decade split distortion
    regime_df = full_df[full_df["timestamp"] >= "2023-01-01"].reset_index(drop=True)

    # 1. Walk-Forward Backtest (Hold out last 30 trading days)
    bt_train = regime_df.iloc[:-backtest_days]
    bt_test = regime_df.iloc[-backtest_days:]
    y_true = bt_test["close_price"].values

    bt_models = {
        "ARIMA": _predict_arima(bt_train, backtest_days),
        "Prophet": _predict_prophet(bt_train, backtest_days),
        "LightGBM": _predict_lightgbm(bt_train, backtest_days),
        "Chronos-Bolt": _predict_chronos(bt_train, backtest_days),
    }

    scorecard = []
    for name, y_pred in bt_models.items():
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
        scorecard.append({"Model": name, "RMSE ($)": round(rmse, 2), "MAPE (%)": round(mape, 2)})

    # Sort leaderboard by lowest MAPE (%)
    scorecard.sort(key=lambda x: x["MAPE (%)"])

    # 2. Full 12-Month Forward Forecast
    last_date = regime_df["timestamp"].iloc[-1]
    last_price = float(regime_df["close_price"].iloc[-1])

    future_dates = [last_date] + [last_date + pd.Timedelta(days=i) for i in range(1, forecast_days + 1)]
    forecasts = {
        "ARIMA": [last_price] + _predict_arima(regime_df, forecast_days),
        "Prophet": [last_price] + _predict_prophet(regime_df, forecast_days),
        "LightGBM": [last_price] + _predict_lightgbm(regime_df, forecast_days),
        "Chronos-Bolt": [last_price] + _predict_chronos(regime_df, forecast_days),
    }

    return {
        "ticker": ticker,
        "last_date": last_date,
        "last_price": last_price,
        "monthly_history": monthly_df,
        "future_dates": future_dates,
        "forecasts": forecasts,
        "scorecard": scorecard,
    }
import warnings
import logging
import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import lightgbm as lgb
import torch
from chronos import BaseChronosPipeline

from config_helper import get_db_config

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

DB_CONFIG = get_db_config()

# Lazy-load Chronos-Bolt once in memory to save RAM and startup time
_CHRONOS_PIPELINE = None

def get_chronos_pipeline():
    global _CHRONOS_PIPELINE
    if _CHRONOS_PIPELINE is None:
        print("Loading Chronos-Bolt Tiny foundation model into memory...")
        _CHRONOS_PIPELINE = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-bolt-tiny",
            device_map="cpu",
            torch_dtype=torch.float32,
        )
    return _CHRONOS_PIPELINE

def fetch_ticker_history(ticker: str) -> pd.DataFrame:
    """Fetches complete split-adjusted history with explicit float casting."""
    conn = psycopg2.connect(**DB_CONFIG)
    query = """
        SELECT t.timestamp, t.open_price, t.high_price, t.low_price, 
               t.close_price, t.volume, t.price_velocity
        FROM price_velocity_ticks t
        JOIN asset_metadata m ON t.asset_id = m.asset_id
        WHERE m.ticker = %s
        ORDER BY t.timestamp ASC;
    """
    try:
        df = pd.read_sql_query(query, conn, params=(ticker,))
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        for col in ["open_price", "high_price", "low_price", "close_price", "price_velocity"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(int)
        return df
    finally:
        conn.close()

# --- INDIVIDUAL MODEL RUNNERS ---

def _predict_arima(train_df: pd.DataFrame, steps: int) -> list:
    model = ARIMA(train_df["close_price"].values, order=(5, 1, 0)).fit()
    return [float(x) for x in model.forecast(steps=steps)]

def _predict_prophet(train_df: pd.DataFrame, steps: int) -> list:
    pdf = train_df[["timestamp", "close_price"]].rename(columns={"timestamp": "ds", "close_price": "y"})
    m = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    m.fit(pdf)
    future = m.make_future_dataframe(periods=steps, freq="D")
    forecast = m.predict(future)
    return [float(x) for x in forecast["yhat"].tail(steps).values]

def _predict_lightgbm(train_df: pd.DataFrame, steps: int) -> list:
    """Multivariate tree model utilizing close_price, volume, and price_velocity lags."""
    data = train_df[["close_price", "volume", "price_velocity"]].copy()
    lags = [1, 3, 5, 10]
    for lag in lags:
        data[f"close_lag_{lag}"] = data["close_price"].shift(lag)
        data[f"vel_lag_{lag}"] = data["price_velocity"].shift(lag)
        data[f"vol_lag_{lag}"] = data["volume"].shift(lag)
    data = data.dropna()

    feature_cols = [c for c in data.columns if "_lag_" in c]
    model = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1)
    model.fit(data[feature_cols], data["close_price"])

    preds = []
    curr = data[feature_cols].iloc[-1:].copy()
    for _ in range(steps):
        next_val = float(model.predict(curr)[0])
        preds.append(next_val)
        curr["close_lag_10"] = curr["close_lag_5"]
        curr["close_lag_5"] = curr["close_lag_3"]
        curr["close_lag_3"] = curr["close_lag_1"]
        curr["close_lag_1"] = next_val
    return preds

def _predict_chronos(train_df: pd.DataFrame, steps: int) -> list:
    """Zero-shot foundation model prediction (handles >64 steps via rolling chunks)."""
    pipeline = get_chronos_pipeline()
    context = list(train_df["close_price"].values[-512:])
    preds = []
    remaining = steps

    while remaining > 0:
        chunk = min(remaining, 64)
        ctx_tensor = torch.tensor([context[-512:]], dtype=torch.float32)
        
        # FIX: Pass ctx_tensor as the first positional argument instead of context=
        forecast = pipeline.predict(ctx_tensor, prediction_length=chunk)
        
        # Index 4 corresponds to the 0.5 median quantile
        median_pred = [float(x) for x in forecast[0, 4, :].numpy()]
        preds.extend(median_pred)
        context.extend(median_pred)
        remaining -= chunk

    return preds[:steps]

# --- TOURNAMENT ORCHESTRATOR ---

def run_full_tournament(ticker: str, forecast_days: int = 365, backtest_days: int = 30) -> dict:
    """
    1. Evaluates all 4 models on a 30-day walk-forward backtest (MAPE & RMSE).
    2. Retrains on full modern-regime data (post-2023) for a 12-month forecast.
    """
    full_df = fetch_ticker_history(ticker)
    if full_df.empty:
        raise ValueError(f"No historical records found for {ticker}")

    # Monthly medians for fast, clean 10-year chart rendering
    monthly_df = full_df.set_index("timestamp")[["close_price"]].resample("ME").median().reset_index()

    # Isolate modern regime (post-2023) to prevent multi-decade split distortion
    regime_df = full_df[full_df["timestamp"] >= "2023-01-01"].reset_index(drop=True)

    # 1. Walk-Forward Backtest (Hold out last 30 trading days)
    bt_train = regime_df.iloc[:-backtest_days]
    bt_test = regime_df.iloc[-backtest_days:]
    y_true = bt_test["close_price"].values

    bt_models = {
        "ARIMA": _predict_arima(bt_train, backtest_days),
        "Prophet": _predict_prophet(bt_train, backtest_days),
        "LightGBM": _predict_lightgbm(bt_train, backtest_days),
        "Chronos-Bolt": _predict_chronos(bt_train, backtest_days),
    }

    scorecard = []
    for name, y_pred in bt_models.items():
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
        scorecard.append({"Model": name, "RMSE ($)": round(rmse, 2), "MAPE (%)": round(mape, 2)})

    # Sort leaderboard by lowest MAPE (%)
    scorecard.sort(key=lambda x: x["MAPE (%)"])

    # 2. Full 12-Month Forward Forecast
    last_date = regime_df["timestamp"].iloc[-1]
    last_price = float(regime_df["close_price"].iloc[-1])

    future_dates = [last_date] + [last_date + pd.Timedelta(days=i) for i in range(1, forecast_days + 1)]
    forecasts = {
        "ARIMA": [last_price] + _predict_arima(regime_df, forecast_days),
        "Prophet": [last_price] + _predict_prophet(regime_df, forecast_days),
        "LightGBM": [last_price] + _predict_lightgbm(regime_df, forecast_days),
        "Chronos-Bolt": [last_price] + _predict_chronos(regime_df, forecast_days),
    }

    return {
        "ticker": ticker,
        "last_date": last_date,
        "last_price": last_price,
        "monthly_history": monthly_df,
        "future_dates": future_dates,
        "forecasts": forecasts,
        "scorecard": scorecard,
    }
