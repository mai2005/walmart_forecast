import numpy as np
import pandas as pd

import config
from src import features


def read_raw():
    train = pd.read_csv(config.TRAIN_FILE, parse_dates=["Date"])
    test = pd.read_csv(config.TEST_FILE, parse_dates=["Date"])
    feats = pd.read_csv(config.FEATURES_FILE, parse_dates=["Date"])
    stores = pd.read_csv(config.STORES_FILE)
    return train, test, feats, stores


def merge_tables(train, feats, stores):
    assert not train.duplicated(["Store", "Dept", "Date"]).any(), "duplicate Store-Dept-Date keys in train"
    assert not feats.duplicated(["Store", "Date"]).any(), "duplicate Store-Date keys in features"
    assert not stores.duplicated(["Store"]).any(), "duplicate Store keys in stores"
    n_before = len(train)
    merged = train.merge(feats, on=["Store", "Date"], how="left", suffixes=("", "_features"), validate="many_to_one")
    assert len(merged) == n_before, "row count changed after merging features"
    assert (merged["IsHoliday"] == merged["IsHoliday_features"]).all(), "IsHoliday differs between train and features"
    merged = merged.drop(columns=["IsHoliday_features"])
    merged = merged.merge(stores, on="Store", how="left", validate="many_to_one")
    assert len(merged) == n_before, "row count changed after merging stores"
    assert merged["Type"].notna().all() and merged["Size"].notna().all(), "stores info missing after merge"
    merged["IsHoliday"] = merged["IsHoliday"].astype(int)
    return merged.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)


def assign_split(df):
    out = df.copy()
    out["split"] = "outside"
    for name, start, end in [("train", config.TRAIN_START, config.TRAIN_END), ("val", config.VAL_START, config.VAL_END), ("test", config.TEST_START, config.TEST_END)]:
        out.loc[(out["Date"] >= start) & (out["Date"] <= end), "split"] = name
    return out


def check_split(df):
    assert (df["split"] != "outside").all(), "rows fall outside every split"
    ranges = {name: (g["Date"].min(), g["Date"].max()) for name, g in df.groupby("split")}
    assert ranges["train"][1] < ranges["val"][0] and ranges["val"][1] < ranges["test"][0], "splits overlap in time"
    for name, expected in config.EXPECTED_WEEKS.items():
        got = df.loc[df["split"] == name, "Date"].nunique()
        assert got == expected, f"{name} has {got} weeks, expected {expected}"


def check_history_alignment(df, n=3000):
    rng = np.random.default_rng(config.SEED)
    sample = df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)]
    lookup = df.set_index(["Store", "Dept", "Date"])["Weekly_Sales"]
    for k in config.LAGS:
        keys = pd.MultiIndex.from_arrays([sample["Store"], sample["Dept"], sample["Date"] - pd.Timedelta(days=7 * k)])
        expected = lookup.reindex(keys).to_numpy()
        got = sample[f"lag_{k}"].to_numpy()
        assert np.array_equal(np.isnan(expected), np.isnan(got)), f"lag_{k} missing pattern is not week aligned"
        assert np.allclose(expected[~np.isnan(expected)], got[~np.isnan(got)]), f"lag_{k} values are not week aligned"


def prepare_model_table(use_cache=True):
    if use_cache and config.MODEL_TABLE_FILE.exists():
        return pd.read_parquet(config.MODEL_TABLE_FILE)
    train, _, feats, stores = read_raw()
    merged = merge_tables(train, feats, stores)
    table = features.add_history_columns(merged)
    table = features.add_calendar_columns(table)
    table = assign_split(table)
    check_split(table)
    check_history_alignment(table)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.MODEL_TABLE_FILE, index=False)
    return table


def get_split(table, *names):
    return table[table["split"].isin(names)].reset_index(drop=True)
