import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

import config
from src import data, features, metrics, models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-retrain", action="store_true")
    args = parser.parse_args()

    best = json.loads(config.BEST_CONFIG_FILE.read_text(encoding="utf-8"))
    table = data.prepare_model_table()
    fit_part = data.get_split(table, "train") if args.no_retrain else data.get_split(table, "train", "val")
    test = data.get_split(table, "test")
    print(f"fit rows {len(fit_part)}, test rows {len(test)}, retrain on train+val: {not args.no_retrain}")

    rows = []
    baseline = models.NaiveBaseline().fit(fit_part)
    pred = baseline.predict(test)
    rows.append({"model": "naive", "use_history": True, "params": "{}", **metrics.evaluate(test["Weekly_Sales"], pred, test["IsHoliday"]), "fit_seconds": 0.0, "predict_seconds": 0.0})
    print("naive fallback usage", baseline.fallback_counts_)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(baseline.fallback_counts_, name="rows").rename_axis("source").to_csv(config.TABLE_DIR / "naive_fallback_test.csv")

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in config.MODEL_NAMES:
        cfg = best[name]
        prep = features.Preprocessor(use_history=cfg["use_history"]).fit(fit_part)
        X_fit, X_test = prep.transform(fit_part), prep.transform(test)
        model = models.build_model(name, cfg["params"], cfg["use_history"])
        pred, fit_s, pred_s = models.fit_and_predict(model, X_fit, fit_part["Weekly_Sales"], X_test)
        rows.append({"model": name, "use_history": cfg["use_history"], "params": json.dumps(cfg["params"]), **metrics.evaluate(test["Weekly_Sales"], pred, test["IsHoliday"]), "fit_seconds": fit_s, "predict_seconds": pred_s})
        joblib.dump({"model": model, "preprocessor": prep}, config.MODEL_DIR / f"{name}.joblib")
        print(name, {k: round(v, 2) for k, v in rows[-1].items() if k in ("MAE", "RMSE", "WMAE")})

    results = pd.DataFrame(rows)
    results.to_csv(config.TEST_RESULTS_FILE, index=False)
    print(results.drop(columns=["params"]).to_string(index=False))


if __name__ == "__main__":
    main()
