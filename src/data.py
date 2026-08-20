from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "return_1",
    "return_6",
    "range_pct",
    "body_pct",
    "upper_wick",
    "lower_wick",
    "volatility_6",
    "volume_ratio",
    "ema_12_ratio",
    "ema_26_ratio",
]


def download_stock_data(
    code="sh.688981",
    start_date="2020-01-01",
    end_date="2026-01-01",
    frequency="5",
    adjustflag="3",
    output_path="688981_5min.csv",
):
    lg = bs.login()
    print("login:", lg.error_code, lg.error_msg)

    rs = bs.query_history_k_data_plus(
        code,
        "date,time,code,open,high,low,close,volume,amount",
        start_date=start_date,
        end_date=end_date,
        frequency=frequency,
        adjustflag=adjustflag,
    )

    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())

    df = pd.DataFrame(rows, columns=rs.fields)
    bs.logout()

    output_path = Path(output_path)
    df.to_csv(output_path, index=False)
    print(df.head())
    print(df.shape)
    print(f"Saved to {output_path}")
    return df


def load_ohlcv(csv_path="688981_5min.csv"):
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(
        df["time"].astype(str).str[:14], format="%Y%m%d%H%M%S"
    )
    df = df.sort_values("datetime").set_index("datetime")
    df = df[["open", "high", "low", "close", "volume", "amount"]]
    return df


def sanity_check(df, expected_bars_per_day=48):
    invalid = df[
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    ]
    print("Invalid OHLC rows:", len(invalid))

    bars_per_day = df.groupby(df.index.date).size()
    print(bars_per_day.value_counts().sort_index())

    abnormal_days = bars_per_day[bars_per_day != expected_bars_per_day]
    print(abnormal_days)
    return invalid, abnormal_days


def add_target(df, horizon=3, horizon_minutes=15):
    future_time = df.index.to_series().shift(-horizon)
    index_series = df.index.to_series()
    valid_horizon = (future_time.dt.date == index_series.dt.date) & (
        (future_time - index_series) == pd.Timedelta(minutes=horizon_minutes)
    )

    df = df.copy()
    df["future_return"] = df["close"].shift(-horizon) / df["close"] - 1
    df.loc[~valid_horizon, "future_return"] = pd.NA
    df = df.dropna(subset=["future_return"])
    df["target"] = (df["future_return"] > 0).astype(int)
    return df


def print_target_summary(df):
    print(df["future_return"].describe())
    print("\nTarget counts:")
    print(df["target"].value_counts())
    print("\nTarget ratio:")
    print(df["target"].value_counts(normalize=True))
    print(
        df["future_return"].quantile(
            [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
    )
    print("Median absolute return:", df["future_return"].abs().median())
    print("P(return > 0.3%):", (df["future_return"] > 0.003).mean())
    print("P(return < -0.3%):", (df["future_return"] < -0.003).mean())


def add_features(df, feature_cols=None, verbose=False):
    df = df.copy()
    df["return_1"] = df["close"].pct_change(1)
    df["return_2"] = df["close"].pct_change(2)
    df["return_3"] = df["close"].pct_change(3)
    df["return_6"] = df["close"].pct_change(6)
    df["return_12"] = df["close"].pct_change(12)

    df["range_pct"] = (df["high"] - df["low"]) / df["open"]
    df["body_pct"] = (df["close"] - df["open"]) / df["open"]
    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["open"]
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["open"]

    df["volatility_3"] = df["return_1"].rolling(3).std()
    df["volatility_6"] = df["return_1"].rolling(6).std()
    df["volatility_12"] = df["return_1"].rolling(12).std()

    df["volume_ratio"] = df["volume"] / df["volume"].rolling(6).mean()

    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()
    df["ema_12_ratio"] = df["close"] / df["ema_12"] - 1
    df["ema_26_ratio"] = df["close"] / df["ema_26"] - 1

    if feature_cols is None:
        feature_cols = FEATURE_COLS
    
    if verbose:
        print(df[feature_cols].isna().sum())
    return df, feature_cols


def prepare_tabular_data(df, feature_cols=None):
    if feature_cols is None:
        feature_cols = FEATURE_COLS
    model_df = df.dropna(subset=feature_cols + ["target"]).copy()
    X = model_df[feature_cols]
    y = model_df["target"]
    return model_df, X, y


def split_train_val_test(X, y, train_frac=0.70, val_end_frac=0.85):
    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * val_end_frac)
    return (
        X.iloc[:train_end],
        y.iloc[:train_end],
        X.iloc[train_end:val_end],
        y.iloc[train_end:val_end],
        X.iloc[val_end:],
        y.iloc[val_end:],
    )


def split_dev_test(X, y, test_start_frac=0.85):
    test_start = int(len(X) * test_start_frac)
    return (
        X.iloc[:test_start],
        y.iloc[:test_start],
        X.iloc[test_start:],
        y.iloc[test_start:],
    )


def create_sequences(X, y, sequence_length):
    X_seq = []
    y_seq = []
    for i in range(sequence_length - 1, len(X)):
        X_seq.append(X[i - sequence_length + 1 : i + 1])
        y_seq.append(y.iloc[i])
    return np.array(X_seq), np.array(y_seq)


def flatten_sequences(X_seq):
    return X_seq.reshape(X_seq.shape[0], -1)


def scale_and_sequence(
    X_train,
    y_train,
    X_val,
    y_val,
    sequence_length,
    scaler=None,
    X_test=None,
    y_test=None,
):
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)

    X_val_scaled = scaler.transform(X_val)
    X_train_seq, y_train_seq = create_sequences(
        X_train_scaled, y_train, sequence_length
    )
    X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val, sequence_length)

    if X_test is None:
        return scaler, X_train_seq, y_train_seq, X_val_seq, y_val_seq

    X_test_scaled = scaler.transform(X_test)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, sequence_length)
    return (
        scaler,
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        X_test_seq,
        y_test_seq,
    )


def prepare_live_sequence(
    df,
    scaler,
    sequence_length,
    feature_cols=None,
):
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    df, _ = add_features(
        df,
        feature_cols=feature_cols,
    )

    features = df[feature_cols].dropna()

    if len(features) < sequence_length:
        return None

    sequence = features.iloc[
        -sequence_length:
    ]

    sequence_scaled = scaler.transform(
        sequence
    )

    return sequence_scaled[np.newaxis, :, :]