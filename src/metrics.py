import numpy as np

import config


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def wmae(y_true, y_pred, is_holiday):
    w = np.where(np.asarray(is_holiday).astype(bool), config.HOLIDAY_WEIGHT, 1)
    return float(np.sum(w * np.abs(np.asarray(y_true) - np.asarray(y_pred))) / np.sum(w))


def evaluate(y_true, y_pred, is_holiday):
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "WMAE": wmae(y_true, y_pred, is_holiday)}
