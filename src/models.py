import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

import config
from src import features


class NaiveBaseline:
    def fit(self, train):
        self.dept_median_ = train.groupby("Dept")["Weekly_Sales"].median()
        self.global_median_ = float(train["Weekly_Sales"].median())
        return self

    def predict(self, df):
        pred = df["lag_1"].copy()
        exact = pred.notna()
        pred = pred.fillna(df["last_obs"])
        last_known = pred.notna() & ~exact
        dept_fill = df["Dept"].map(self.dept_median_)
        pred = pred.fillna(dept_fill)
        dept_used = pred.notna() & ~exact & ~last_known
        pred = pred.fillna(self.global_median_)
        global_used = ~(exact | last_known | dept_used)
        self.fallback_counts_ = {
            "exact_previous_week": int(exact.sum()),
            "last_known_observation": int(last_known.sum()),
            "dept_median": int(dept_used.sum()),
            "global_median": int(global_used.sum()),
        }
        return pred.to_numpy()


def build_model(name, params, use_history=True):
    if name == "decision_tree":
        return DecisionTreeRegressor(random_state=config.SEED, **params)
    if name == "random_forest":
        return RandomForestRegressor(random_state=config.SEED, n_jobs=-1, **params)
    if name == "hist_gradient_boosting":
        columns = features.feature_columns(use_history)
        cat_mask = [c in config.CATEGORICAL_FEATURES for c in columns]
        return HistGradientBoostingRegressor(random_state=config.SEED, early_stopping=False, categorical_features=cat_mask, **params)
    raise ValueError(f"unknown model: {name}")


def fit_and_predict(model, X_train, y_train, X_eval):
    t0 = time.perf_counter()
    model.fit(X_train.to_numpy(), np.asarray(y_train))
    fit_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(X_eval.to_numpy())
    predict_seconds = time.perf_counter() - t0
    return pred, fit_seconds, predict_seconds
