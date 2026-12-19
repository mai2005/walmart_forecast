from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE_DIR = ROOT.parent / "archive"
TRAIN_FILE = ARCHIVE_DIR / "train - Walmart Sales Forecast.csv"
TEST_FILE = ARCHIVE_DIR / "test - Walmart Sales Forecast.csv"
FEATURES_FILE = ARCHIVE_DIR / "features - Walmart Sales Forecast.csv"
STORES_FILE = ARCHIVE_DIR / "stores - Walmart Sales Forecast.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"
MODEL_TABLE_FILE = PROCESSED_DIR / "model_table.parquet"
VALIDATION_RESULTS_FILE = TABLE_DIR / "validation_results.csv"
BEST_CONFIG_FILE = TABLE_DIR / "best_config.json"
TEST_RESULTS_FILE = TABLE_DIR / "test_results.csv"

SEED = 42

TRAIN_START = "2010-02-05"
TRAIN_END = "2012-01-27"
VAL_START = "2012-02-03"
VAL_END = "2012-07-27"
TEST_START = "2012-08-03"
TEST_END = "2012-10-26"
EXPECTED_WEEKS = {"train": 104, "val": 26, "test": 13}

HOLIDAY_WEIGHT = 5
LAGS = [1, 2, 4]
ROLL_WINDOWS = [4, 8]

DROPPED_COLUMNS = ["Temperature", "Fuel_Price", "CPI", "Unemployment", "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
BASE_FEATURES = ["Store", "Dept", "Type", "Size", "month", "week", "IsHoliday"]
HISTORY_FEATURES = ["lag_1", "lag_2", "lag_4", "roll_mean_4", "roll_std_4", "roll_mean_8", "roll_std_8"]
CATEGORICAL_FEATURES = ["Store", "Dept"]

MODEL_NAMES = ["decision_tree", "random_forest", "hist_gradient_boosting"]
PARAM_GRIDS = {
    "decision_tree": {"max_depth": [8, 12, 16], "min_samples_leaf": [20, 50]},
    "random_forest": {"n_estimators": [100, 200], "max_depth": [12, 20], "min_samples_leaf": [5, 20], "max_features": [0.5]},
    "hist_gradient_boosting": {"learning_rate": [0.05, 0.1], "max_iter": [200, 500], "max_leaf_nodes": [31, 63]},
}
QUICK_PARAM_GRIDS = {
    "decision_tree": {"max_depth": [8], "min_samples_leaf": [50]},
    "random_forest": {"n_estimators": [20], "max_depth": [12], "min_samples_leaf": [20], "max_features": [0.5]},
    "hist_gradient_boosting": {"learning_rate": [0.1], "max_iter": [100], "max_leaf_nodes": [31]},
}
