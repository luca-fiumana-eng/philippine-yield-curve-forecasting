"""Optional origin-by-origin refits. Archived components are the evaluation inputs."""
import pandas as pd
from .data import TENORS

LAGS = {"US_10Y_Yield": 0, "US_Fed_Funds_Rate": 0, "Unemployment_Rate": 26,
        "US_GDP_Rate": 26, "PH_Inflation_Rate": 4, "PH_GDP_Rate": 26}


def xgb_features(history):
    return pd.DataFrame({name: history[name].reindex(history.index - pd.Timedelta(weeks=lag)).to_numpy()
                         for name, lag in LAGS.items()}, index=history.index)


def refit_at(history, origin, weeks):
    """Return two labeled forecasts. Log any last-value fallback explicitly."""
    import warnings
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    past = history.sort_index().loc[:origin]
    if past.index[-1] != origin or not past.index.is_unique:
        raise ValueError("A unique observed origin is required")
    x = xgb_features(past)
    dates = x.dropna().index
    targets = dates + pd.Timedelta(weeks=weeks)
    usable = (targets < origin) & targets.isin(past.index)
    if usable.sum() < 52:
        raise ValueError("Insufficient matured training examples")
    learner = MultiOutputRegressor(XGBRegressor(n_estimators=100, max_depth=3, learning_rate=.1,
                                                  random_state=42, verbosity=0))
    learner.fit(x.loc[dates[usable]], past.loc[targets[usable], TENORS].to_numpy())
    out = pd.DataFrame({"XGBoost": learner.predict(x.loc[[origin]])[0]}, index=TENORS)
    for tenor in TENORS:
        series = past[tenor]
        model = SARIMAX(series, order=(1,1,1), seasonal_order=(0,0,0,0),
                        enforce_stationarity=False, enforce_invertibility=False)
        try:
            fit = model.fit(disp=False, maxiter=200, method="lbfgs")
            out.loc[tenor,"SARIMAX"] = fit.forecast(weeks).iloc[-1]
        except (ValueError, ArithmeticError, RuntimeError) as error:
            warnings.warn(f"{tenor} at {origin}: last-value fallback ({error})", RuntimeWarning)
            out.loc[tenor,"SARIMAX"] = series.iloc[-1]
    return out
