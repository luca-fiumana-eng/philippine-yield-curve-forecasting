"""Reproduce the two frozen scorecards and validation-only research experiment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_archive
from .kalman import reconstruct
from .evaluation import score
from .plots import figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    frames, summaries, tenors, losses, weights = {}, {}, {}, {}, {}
    for split in ["validation", "test"]:
        raw, configs, curves = load_archive(args.data, split)
        frame = reconstruct(raw, configs)
        for actual, expected in [("Kalman","y_pred_kalman"),("updated_weight","w_xgb")]:
            np.testing.assert_allclose(frame[actual],frame[expected],atol=1e-10,rtol=0)
        frames[split] = frame
        summaries[split], tenors[split], losses[split] = score(frame)
        scored = frame.loc[~frame.is_future].copy()
        scored["at_cap"] = np.isclose(scored.issued_weight, .30, rtol=0, atol=1e-12)
        weights[split] = scored.groupby("horizon_m")[["issued_weight","updated_weight","at_cap"]].mean()
        if split == "validation":
            alternative = reconstruct(raw, configs, cross_moment=True)
            result = score(alternative)[0].rename(columns={"Kalman":"cross_moment"})
            result["original"] = summaries[split].Kalman
            result[["RW","original","cross_moment"]].to_csv(tables/"cross_moment_validation.csv")
    def stack(parts):
        return pd.concat(parts,names=["split"])
    summary, tenor, daily = map(stack, [summaries,tenors,losses])
    for name,tab in [("rmse_dm",summary),("rmse_by_tenor",tenor),("loss_by_date",daily),("weights",stack(weights))]:
        tab.to_csv(tables/(name+".csv"))
    figures(curves,frames,summary,tenor,daily,args.out/"figures")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
