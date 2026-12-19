import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from src import data


def main():
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    train, test, feats, stores = data.read_raw()
    merged = data.merge_tables(train, feats, stores)
    labeled = data.assign_split(merged)
    data.check_split(labeled)

    overview = pd.DataFrame([
        {"file": name, "rows": len(df), "columns": df.shape[1], "date_min": df["Date"].min() if "Date" in df else None, "date_max": df["Date"].max() if "Date" in df else None}
        for name, df in [("train", train), ("test", test), ("features", feats), ("stores", stores)]
    ])
    overview.to_csv(config.TABLE_DIR / "file_overview.csv", index=False)

    missing = merged.isna().sum().rename("missing").to_frame()
    missing["ratio"] = missing["missing"] / len(merged)
    missing.to_csv(config.TABLE_DIR / "missing_values.csv")

    sales = merged["Weekly_Sales"]
    summary = sales.describe().to_frame("Weekly_Sales")
    summary.loc["negative_rows"] = int((sales < 0).sum())
    summary.loc["zero_rows"] = int((sales == 0).sum())
    summary.loc["below_minus_1_rows"] = int((sales < -1).sum())
    summary.to_csv(config.TABLE_DIR / "sales_summary.csv")

    split_rows = []
    for name, g in labeled.groupby("split"):
        split_rows.append({"split": name, "start": g["Date"].min().date(), "end": g["Date"].max().date(), "weeks": g["Date"].nunique(), "rows": len(g), "store_dept_groups": g.groupby(["Store", "Dept"]).ngroups, "holiday_weeks": g.loc[g["IsHoliday"] == 1, "Date"].nunique()})
    pd.DataFrame(split_rows).set_index("split").loc[["train", "val", "test"]].to_csv(config.TABLE_DIR / "split_summary.csv")

    counts = pd.DataFrame({"stage": ["raw train", "after merge features and stores"], "rows": [len(train), len(merged)]})
    counts.to_csv(config.TABLE_DIR / "sample_counts.csv", index=False)

    gaps = merged.sort_values(["Store", "Dept", "Date"]).groupby(["Store", "Dept"])["Date"].diff().dt.days
    series_len = merged.groupby(["Store", "Dept"]).size()
    pd.DataFrame({"metric": ["store_dept_groups", "groups_with_all_143_weeks", "groups_below_143_weeks", "groups_below_10_weeks", "week_gaps_over_7_days"], "value": [len(series_len), int((series_len == 143).sum()), int((series_len < 143).sum()), int((series_len < 10).sum()), int((gaps > 7).sum())]}).to_csv(config.TABLE_DIR / "series_profile.csv", index=False)

    merged.groupby("IsHoliday")["Weekly_Sales"].agg(["count", "mean", "median", "std"]).to_csv(config.TABLE_DIR / "holiday_profile.csv")
    merged.groupby("Type")["Weekly_Sales"].agg(["count", "mean", "median"]).join(stores.groupby("Type")["Store"].nunique().rename("stores")).to_csv(config.TABLE_DIR / "store_type_profile.csv")
    merged.groupby("Dept")["Weekly_Sales"].mean().sort_values(ascending=False).to_csv(config.TABLE_DIR / "department_mean_sales.csv")
    merged.groupby("Store")["Weekly_Sales"].mean().sort_values(ascending=False).to_csv(config.TABLE_DIR / "store_mean_sales.csv")

    md_cols = [f"MarkDown{i}" for i in range(1, 6)]
    md = merged.assign(period=merged["Date"].dt.to_period("Q").astype(str)).groupby("period")[md_cols].agg(lambda s: s.notna().mean())
    md.to_csv(config.TABLE_DIR / "markdown_coverage_by_quarter.csv")

    weekly = merged.groupby("Date").agg(total_sales=("Weekly_Sales", "sum"), is_holiday=("IsHoliday", "max"))
    weekly.to_csv(config.TABLE_DIR / "weekly_profile.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(sales.clip(upper=sales.quantile(0.99)), bins=80)
    ax.set_xlabel("Weekly_Sales (clipped at 99th percentile)")
    ax.set_ylabel("rows")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "sales_distribution.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(weekly.index, weekly["total_sales"])
    ax.scatter(weekly.index[weekly["is_holiday"] == 1], weekly.loc[weekly["is_holiday"] == 1, "total_sales"], color="red", label="holiday week")
    for edge in [config.VAL_START, config.TEST_START]:
        ax.axvline(pd.Timestamp(edge), color="gray", linestyle="--")
    ax.set_ylabel("total weekly sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "weekly_total_sales.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([merged.loc[merged["Type"] == t, "Weekly_Sales"].clip(upper=sales.quantile(0.99)) for t in sorted(merged["Type"].unique())], tick_labels=sorted(merged["Type"].unique()))
    ax.set_xlabel("Type")
    ax.set_ylabel("Weekly_Sales (clipped)")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "sales_by_type.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for c in md_cols:
        ax.plot(md.index, md[c], marker="o", label=c)
    ax.set_ylabel("share of rows with value")
    ax.tick_params(axis="x", rotation=90)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "markdown_coverage.png", dpi=130)
    plt.close(fig)
    print(pd.read_csv(config.TABLE_DIR / "split_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
