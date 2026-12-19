import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config
from src import data, metrics, models

IMPORTANCE_SAMPLE = 10000
IMPORTANCE_REPEATS = 3
TOP_DEPTS = 10


def load_predictions(table):
    fit_part = data.get_split(table, "train", "val")
    test = data.get_split(table, "test")
    preds = {"naive": models.NaiveBaseline().fit(fit_part).predict(test)}
    loaded = {}
    for name in config.MODEL_NAMES:
        obj = joblib.load(config.MODEL_DIR / f"{name}.joblib")
        X = obj["preprocessor"].transform(test)
        preds[name] = obj["model"].predict(X.to_numpy())
        loaded[name] = (obj, X)
    return test, preds, loaded


def importance_tables(test, loaded):
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(test), size=min(IMPORTANCE_SAMPLE, len(test)), replace=False)
    rows = []
    for name, (obj, X) in loaded.items():
        Xs, ys = X.iloc[idx], test["Weekly_Sales"].to_numpy()[idx]
        res = permutation_importance(obj["model"], Xs.to_numpy(), ys, scoring="neg_mean_absolute_error", n_repeats=IMPORTANCE_REPEATS, random_state=config.SEED, n_jobs=1)
        for col, mean, std in zip(Xs.columns, res.importances_mean, res.importances_std):
            rows.append({"model": name, "feature": col, "mae_increase": mean, "std": std})
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLE_DIR / "permutation_importance.csv", index=False)
    return out


def error_by_group(test, preds):
    top = test.groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False).head(TOP_DEPTS).index
    groupings = {
        "Type": test["Type"],
        "IsHoliday": test["IsHoliday"],
        "Dept_top": test["Dept"].where(test["Dept"].isin(top), -1),
        "Date": test["Date"].dt.date,
    }
    rows = []
    for var, key in groupings.items():
        for level, idx in test.groupby(key).groups.items():
            pos = test.index.get_indexer(idx)
            y = test["Weekly_Sales"].to_numpy()[pos]
            for name, pred in preds.items():
                rows.append({"group_var": var, "group": level, "model": name, "rows": len(pos), "MAE": metrics.mae(y, pred[pos]), "RMSE": metrics.rmse(y, pred[pos])})
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLE_DIR / "error_by_group.csv", index=False)
    return out


def make_figures(test, preds, importance, errors, best_name):
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    y = test["Weekly_Sales"].to_numpy()
    p = preds[best_name]
    hi = np.quantile(y, 0.99)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.hexbin(np.clip(y, 0, hi), np.clip(p, 0, hi), gridsize=60, bins="log", cmap="viridis")
    ax.plot([0, hi], [0, hi], color="red", linewidth=1)
    ax.set_xlabel("actual Weekly_Sales (clipped to 0..99th pct)")
    ax.set_ylabel(f"predicted ({best_name})")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "pred_vs_actual.png", dpi=130)
    plt.close(fig)

    weekly = pd.DataFrame({"Date": test["Date"], "actual": y, **{n: v for n, v in preds.items()}}).groupby("Date").sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weekly.index, weekly["actual"], color="black", linewidth=2, label="actual")
    for n in preds:
        ax.plot(weekly.index, weekly[n], label=n)
    holiday = test.loc[test["IsHoliday"] == 1, "Date"].unique()
    for d in holiday:
        ax.axvline(d, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("total weekly sales")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "weekly_total_pred_vs_actual.png", dpi=130)
    plt.close(fig)

    imp = importance[importance["model"] == best_name].sort_values("mae_increase")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp["feature"], imp["mae_increase"], xerr=imp["std"])
    ax.set_xlabel("MAE increase when feature is permuted")
    ax.set_title(best_name)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "permutation_importance.png", dpi=130)
    plt.close(fig)

    t = errors[errors["group_var"] == "Type"].pivot(index="group", columns="model", values="MAE")
    fig, ax = plt.subplots(figsize=(7, 4))
    t.plot.bar(ax=ax)
    ax.set_ylabel("MAE")
    ax.set_xlabel("Type")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "mae_by_type.png", dpi=130)
    plt.close(fig)


def main():
    table = data.prepare_model_table()
    test, preds, loaded = load_predictions(table)
    best = json.loads(config.BEST_CONFIG_FILE.read_text(encoding="utf-8"))
    best_name = min(best, key=lambda n: best[n]["val_MAE"])
    importance = importance_tables(test, loaded)
    errors = error_by_group(test, preds)
    make_figures(test, preds, importance, errors, best_name)
    print("model chosen by validation MAE for plots:", best_name)
    print(importance[importance["model"] == best_name].sort_values("mae_increase", ascending=False).head(8).to_string(index=False))
    print(errors[errors["group_var"].isin(["Type", "IsHoliday"])].pivot_table(index=["group_var", "group"], columns="model", values="MAE").round(1).to_string())


if __name__ == "__main__":
    main()
