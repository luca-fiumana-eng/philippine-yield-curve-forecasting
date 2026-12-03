"""Tenor-first RMSE and paired, date-level Diebold-Mariano statistics."""
from math import erfc, sqrt
import numpy as np
import pandas as pd
from .data import WEEKS, TENORS

MODELS = ["RW", "Fixed", "SARIMAX", "XGBoost", "Kalman"]


def dm(differential, lag):
    d = np.asarray(differential, dtype=float)
    n = len(d)
    if n <= lag or not np.isfinite(d).all():
        raise ValueError("Incomplete or too short a loss series")
    u = d - d.mean()
    long_run = u @ u / n
    for k in range(1, lag + 1):
        long_run += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    if long_run <= 0:
        return np.nan, np.nan
    statistic = d.mean() / sqrt(long_run / n)
    return statistic, erfc(abs(statistic) / sqrt(2))


def score(frame):
    rows = frame.loc[~frame.is_future].rename(columns={"y_pred_sar": "SARIMAX", "y_pred_xgb": "XGBoost"})
    if rows[MODELS + ["y_true"]].isna().any().any():
        raise ValueError("Incomplete model comparison")
    counts = rows.groupby(["horizon_m", "date"]).tenor.nunique()
    if not counts.eq(len(TENORS)).all():
        raise ValueError("Each origin requires the full curve")
    loss = rows[MODELS].sub(rows.y_true, axis=0).pow(2)
    indexed = pd.concat([rows[["horizon_m","tenor","date","target_date"]], loss], axis=1)
    by_tenor = indexed.groupby(["horizon_m","tenor"])[MODELS].mean().pow(.5)
    daily = indexed.groupby(["horizon_m","date","target_date"])[MODELS].mean()
    summary = by_tenor.groupby(level=0).mean()
    for h in summary.index:
        sample = daily.loc[h].sort_index()
        summary.loc[h, "origins"] = len(sample)
        for benchmark in ["RW","Fixed"]:
            stat, p = dm(sample.Kalman - sample[benchmark], WEEKS[h]-1)
            summary.loc[h, "DM_vs_"+benchmark] = stat
            summary.loc[h, "p_vs_"+benchmark] = p
    return summary, by_tenor, daily
