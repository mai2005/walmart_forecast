import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src import data, features, metrics, models


def param_combinations(grid):
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    grids = config.QUICK_PARAM_GRIDS if args.quick else config.PARAM_GRIDS

    table = data.prepare_model_table(use_cache=not args.refresh)
    train = data.get_split(table, "train")
    val = data.get_split(table, "val")
    print(f"train rows {len(train)}, validation rows {len(val)}")

    rows = []
    baseline = models.NaiveBaseline().fit(train)
    pred = baseline.predict(val)
    rows.append({"model": "naive", "use_history": True, "params": "{}", **metrics.evaluate(val["Weekly_Sales"], pred, val["IsHoliday"]), "fit_seconds": 0.0, "predict_seconds": 0.0})
    print("naive", rows[-1])
    print("naive fallback usage", baseline.fallback_counts_)
    pd.Series(baseline.fallback_counts_, name="rows").rename_axis("source").to_csv(config.TABLE_DIR / "naive_fallback_validation.csv")

    for use_history in [True, False]:
        prep = features.Preprocessor(use_history=use_history).fit(train)
        X_train, X_val = prep.transform(train), prep.transform(val)
        for name in config.MODEL_NAMES:
            for params in param_combinations(grids[name]):
                model = models.build_model(name, params, use_history)
                pred, fit_s, pred_s = models.fit_and_predict(model, X_train, train["Weekly_Sales"], X_val)
                result = metrics.evaluate(val["Weekly_Sales"], pred, val["IsHoliday"])
                rows.append({"model": name, "use_history": use_history, "params": json.dumps(params), **result, "fit_seconds": fit_s, "predict_seconds": pred_s})
                print(name, use_history, params, {k: round(v, 2) for k, v in result.items()}, f"fit {fit_s:.1f}s")

    results = pd.DataFrame(rows)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.VALIDATION_RESULTS_FILE, index=False)

    ml = results[results["model"] != "naive"]
    best_per_mode = {mode: sum(ml[(ml["model"] == n) & (ml["use_history"] == mode)]["MAE"].min() for n in config.MODEL_NAMES) for mode in [True, False]}
    chosen_mode = min(best_per_mode, key=best_per_mode.get)
    print("sum of best validation MAE per feature mode (use_history):", best_per_mode, "-> chosen", chosen_mode)
    best = {}
    for name in config.MODEL_NAMES:
        top = ml[(ml["model"] == name) & (ml["use_history"] == chosen_mode)].sort_values("MAE").iloc[0]
        best[name] = {"use_history": bool(top["use_history"]), "params": json.loads(top["params"]), "val_MAE": float(top["MAE"]), "val_RMSE": float(top["RMSE"]), "val_WMAE": float(top["WMAE"])}
    config.BEST_CONFIG_FILE.write_text(json.dumps(best, indent=2), encoding="utf-8")

    count_rows = []
    prep = features.Preprocessor(use_history=True).fit(train)
    for split_name in ["train", "val", "test"]:
        part = data.get_split(table, split_name)
        X = prep.transform(part)
        count_rows.append({"split": split_name, "rows_before": len(part), "rows_after_preprocessing": len(X), "lag_1_filled": int(part["lag_1"].isna().sum()), "roll_mean_4_filled": int(part["roll_mean_4"].isna().sum()), "n_features": X.shape[1]})
    pd.DataFrame(count_rows).to_csv(config.TABLE_DIR / "sample_counts_model.csv", index=False)
    feature_table = pd.DataFrame({"group": ["base"] * len(config.BASE_FEATURES) + ["history"] * len(config.HISTORY_FEATURES), "feature": config.BASE_FEATURES + config.HISTORY_FEATURES})
    feature_table.to_csv(config.TABLE_DIR / "feature_list.csv", index=False)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
