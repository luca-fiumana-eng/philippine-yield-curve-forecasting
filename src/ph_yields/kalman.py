"""Active weight block of the five-state filter. Other blocks decouple in the final specification."""
import numpy as np
import pandas as pd
from .data import WEEKS


def replay(group, config, *, cross_moment=False):
    """Emit first, then assimilate the error maturing on this calendar date."""
    history = group.sort_values("date").set_index("date", verify_integrity=True)
    lag = pd.Timedelta(weeks=WEEKS[int(config.name)])
    decay = config.error_decay
    weight = 1 - config.initial_sarimax_weight
    variance, vx, vs, cross = .01, .1, .1, 0.
    output = []
    for step, row in enumerate(history.itertuples()):
        if step:
            variance += config.Q_weight
        issued = weight
        prediction = issued * row.y_pred_xgb + (1 - issued) * row.y_pred_sar
        origin = row.Index - lag
        if origin in history.index:
            old = history.loc[origin]
            if not old.is_future and np.isfinite(old.y_true):
                ex = old.y_pred_xgb - old.y_true
                es = old.y_pred_sar - old.y_true
                vx = decay * vx + (1 - decay) * ex**2
                vs = decay * vs + (1 - decay) * es**2
                cross = decay * cross + (1 - decay) * ex * es
                joint = cross if cross_moment else 0.
                disagreement = vx + vs - 2 * joint
                if disagreement > 1e-12 * max(vx + vs, 1.):
                    target = (vs - joint) / disagreement
                    gain = variance / (variance + config.R_weight)
                    weight = np.clip(weight + gain * (target - weight),
                                     config.weight_min, config.weight_max)
                    variance *= 1 - gain
        output.append((issued, weight, prediction))
    return pd.DataFrame(output, index=history.index, columns=["issued_weight", "updated_weight", "Kalman"])


def reconstruct(frame, configs, *, cross_moment=False):
    parts = []
    for (h, tenor), group in frame.groupby(["horizon_m", "tenor"]):
        result = replay(group, configs.loc[h], cross_moment=cross_moment)
        parts.append(result.assign(horizon_m=h, tenor=tenor).reset_index())
    return frame.merge(pd.concat(parts), on=["date", "tenor", "horizon_m"], validate="1:1")
