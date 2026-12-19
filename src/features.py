import numpy as np
import pandas as pd

import config


def add_history_columns(df):
    weeks = pd.date_range(df["Date"].min(), df["Date"].max(), freq="7D")
    wide = df.pivot(index="Date", columns=["Store", "Dept"], values="Weekly_Sales").reindex(weeks)
    assert wide.notna().to_numpy().sum() == len(df), "some rows are not on the weekly grid"
    date_idx = wide.index.get_indexer(df["Date"])
    col_idx = wide.columns.get_indexer(pd.MultiIndex.from_arrays([df["Store"], df["Dept"]]))
    out = df.copy()
    for k in config.LAGS:
        out[f"lag_{k}"] = wide.shift(k).to_numpy()[date_idx, col_idx]
    shifted = wide.shift(1)
    for w in config.ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = shifted.rolling(w, min_periods=1).mean().to_numpy()[date_idx, col_idx]
        out[f"roll_std_{w}"] = shifted.rolling(w, min_periods=2).std().to_numpy()[date_idx, col_idx]
    out["last_obs"] = wide.ffill().shift(1).to_numpy()[date_idx, col_idx]
    return out


def add_calendar_columns(df):
    out = df.copy()
    out["month"] = out["Date"].dt.month
    out["week"] = out["Date"].dt.isocalendar().week.astype(int)
    return out


def feature_columns(use_history):
    return config.BASE_FEATURES + (config.HISTORY_FEATURES if use_history else [])


class Preprocessor:
    def __init__(self, use_history=True):
        self.use_history = use_history

    def fit(self, train):
        self.dept_median_ = train.groupby("Dept")["Weekly_Sales"].median()
        self.global_median_ = float(train["Weekly_Sales"].median())
        self.type_map_ = {t: i for i, t in enumerate(sorted(train["Type"].unique()))}
        return self

    def fallback(self, df):
        return df["last_obs"].fillna(df["Dept"].map(self.dept_median_)).fillna(self.global_median_)

    def transform(self, df):
        out = df.copy()
        out["Type"] = out["Type"].map(self.type_map_).fillna(-1).astype(int)
        if self.use_history:
            fb = self.fallback(df)
            for k in config.LAGS:
                out[f"lag_{k}"] = df[f"lag_{k}"].fillna(fb)
            for w in config.ROLL_WINDOWS:
                out[f"roll_mean_{w}"] = df[f"roll_mean_{w}"].fillna(fb)
                out[f"roll_std_{w}"] = df[f"roll_std_{w}"].fillna(0.0)
        X = out[feature_columns(self.use_history)].astype(float)
        assert not np.isnan(X.to_numpy()).any(), "NaN left after preprocessing"
        return X
