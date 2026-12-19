import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from src import data, features, metrics, models


def synthetic_table():
    dates = pd.date_range("2010-02-05", periods=12, freq="7D")
    rows = []
    for dept, skip in [(1, [5]), (2, [])]:
        for i, d in enumerate(dates):
            if i in skip:
                continue
            rows.append({"Store": 1, "Dept": dept, "Date": d, "Weekly_Sales": float(100 * dept + i), "IsHoliday": 0, "Type": "A", "Size": 1000})
    return pd.DataFrame(rows).sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)


def test_lag_uses_exact_week_not_previous_row():
    out = features.add_history_columns(synthetic_table())
    row = out[(out["Dept"] == 1) & (out["Date"] == pd.Timestamp("2010-02-05") + pd.Timedelta(days=7 * 6))].iloc[0]
    assert np.isnan(row["lag_1"])
    assert row["lag_2"] == 104
    assert row["last_obs"] == 104


def test_rolling_excludes_current_week():
    out = features.add_history_columns(synthetic_table())
    row = out[(out["Dept"] == 2) & (out["Date"] == pd.Timestamp("2010-02-05") + pd.Timedelta(days=7 * 5))].iloc[0]
    assert row["roll_mean_4"] == np.mean([200 + 1, 200 + 2, 200 + 3, 200 + 4])


def test_history_does_not_depend_on_future_rows():
    table = synthetic_table()
    cut = pd.Timestamp("2010-02-05") + pd.Timedelta(days=7 * 7)
    full = features.add_history_columns(table)
    part = features.add_history_columns(table[table["Date"] <= cut].reset_index(drop=True))
    cols = [c for c in full.columns if c.startswith(("lag_", "roll_")) or c == "last_obs"]
    left = full[full["Date"] <= cut].sort_values(["Dept", "Date"])[cols].reset_index(drop=True)
    right = part.sort_values(["Dept", "Date"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_preprocessor_has_no_nan_and_handles_unseen_type():
    out = features.add_history_columns(synthetic_table())
    out = features.add_calendar_columns(out)
    prep = features.Preprocessor().fit(out)
    unseen = out.copy()
    unseen["Type"] = "Z"
    X = prep.transform(unseen)
    assert not X.isna().any().any()
    assert (X["Type"] == -1).all()


def test_naive_baseline_fallback_order():
    out = features.add_history_columns(synthetic_table())
    base = models.NaiveBaseline().fit(out)
    pred = base.predict(out)
    first = out.index[(out["Dept"] == 2) & (out["Date"] == out["Date"].min())][0]
    assert pred[first] == out.loc[out["Dept"] == 2, "Weekly_Sales"].median()
    assert base.fallback_counts_["exact_previous_week"] + base.fallback_counts_["last_known_observation"] + base.fallback_counts_["dept_median"] + base.fallback_counts_["global_median"] == len(out)


def test_wmae_by_hand():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 20.0, 25.0])
    h = np.array([0, 0, 1])
    assert metrics.mae(y, p) == (2 + 0 + 5) / 3
    assert metrics.wmae(y, p, h) == (1 * 2 + 1 * 0 + 5 * 5) / (1 + 1 + 5)
    assert np.isclose(metrics.rmse(y, p), np.sqrt((4 + 0 + 25) / 3))


def test_real_data_merge_and_split():
    train, _, feats, stores = data.read_raw()
    merged = data.merge_tables(train, feats, stores)
    assert len(merged) == len(train)
    labeled = data.assign_split(merged)
    data.check_split(labeled)
    sizes = labeled.groupby("split")["Date"].nunique().to_dict()
    assert sizes == config.EXPECTED_WEEKS
