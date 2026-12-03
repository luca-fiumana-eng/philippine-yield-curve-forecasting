"""Calendar joins and archive integrity checks."""
from pathlib import Path
import numpy as np
import pandas as pd

TENORS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "20Y"]
WEEKS = {1: 4, 3: 13, 6: 26, 12: 52}
FIXED = {1: .10, 3: .15, 6: .15, 12: 0.}
KEY = ["date", "tenor", "horizon_m"]


def load_archive(root: Path, split: str):
    directory = root / split
    pred, weights = [pd.read_csv(directory / f"kalman_{name}_long.csv",
                                 parse_dates=["date"]) for name in ("predictions", "weights")]
    frame = pred.merge(weights, on=KEY + ["is_future"], validate="1:1", how="outer", indicator=True)
    if not frame["_merge"].eq("both").all():
        raise ValueError("Prediction and weight archives have different keys")
    frame = frame.drop(columns="_merge")
    curves = pd.read_excel(root / "macro_data_weekly.xlsx", index_col="Date")[TENORS]
    levels = curves.rename_axis("date").reset_index().melt("date", var_name="tenor", value_name="RW")
    frame = frame.merge(levels, on=["date", "tenor"], how="left", validate="m:1")
    frame["target_date"] = frame.date + pd.to_timedelta(frame.horizon_m.map(WEEKS) * 7, unit="D")
    targets = levels.rename(columns={"date": "target_date", "RW": "observed"})
    frame = frame.merge(targets, on=["target_date", "tenor"], how="left", validate="m:1")
    historical = frame.loc[~frame.is_future]
    if historical[["RW", "observed", "y_true"]].isna().any().any():
        raise ValueError("Historical row missing an origin or target observation")
    np.testing.assert_allclose(historical.y_true, historical.observed, rtol=0, atol=1e-10)
    frame["Fixed"] = frame.RW + frame.horizon_m.map(FIXED) * (frame.y_pred_xgb - frame.RW)
    config = pd.read_csv(directory / "kalman_configs.csv").set_index("horizon_m")
    return frame, config, curves
