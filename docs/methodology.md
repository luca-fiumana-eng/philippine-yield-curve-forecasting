# Forecast origins, state dynamics and inference

## Weekly clock

For tenor $j$, the record indexed by $t$ contains a forecast of the yield $y_{j,t+h}$, measured in percent. Horizons of 1, 3, 6 and 12 months mean exactly 4, 13, 26 and 52 weeks. Each date join uses calendar time. Each horizon and maturity has its own filter, initialized independently in each split. The following schematics reproduce the author's original engineering drawings.

![Component forecasts, weighting and disabled correction branches](diagrams/slide-1.png)

The first drawing shows the development architecture, including optional bias, trend and forecast-macro branches. Their contributions to the published forecast are zero.

XGBoost fits yield **levels** separately for each tenor and horizon. Its six macro inputs are the US ten-year yield and federal funds rate at the origin, US unemployment and GDP with 26-week lags, Philippine inflation with a four-week lag and Philippine GDP with a 26-week lag. The historical notebook uses 100 trees, depth 3, learning rate 0.1 and seed 42. A training target must precede the origin in its direct XGBoost refit. The univariate SARIMAX implementation uses ARIMA(1,1,1), expanding history through the origin, no exogenous variables and the last of the next $h$ predicted levels. Archive replay uses the saved component forecasts.

## State model and measurement

The state order is **level, trend, XGBoost bias, SARIMAX bias, XGBoost weight**. The measurement row is **H = [1, 0, 0, 0, 0]**. Each row of the transition matrix **F** gives the next component, and each column identifies a previous component.

| Next state ↓ / previous state → | Level | Trend | XGB bias | SAR bias | XGB weight |
|---|---:|---:|---:|---:|---:|
| Level | 1 | 1 | 0 | 0 | 0 |
| Trend | 0 | φ | 0 | 0 | 0 |
| XGB bias | 0 | 0 | 0.95 | 0 | 0 |
| SAR bias | 0 | 0 | 0 | 0.95 | 0 |
| XGB weight | 0 | 0 | 0 | 0 | 1 |

The time update is $x^-=Fx^+$, $P^-=FP^+F^\top+Q$, with diagonal $Q$. For the observed yield the innovation is $v=y-Hx^-$, $S=HP^-H^\top+R$, $K=P^-H^\top S^{-1}$, $x^+=x^-+Kv$ and $P^+=(I-KH)P^-$. The notebook uses $R=R_\mathrm{base}+(V_X+V_S)/2$. The prior covariance is block diagonal. The level measurement cannot update the weight through a cross-covariance under these dynamics. The weight receives a **separate scalar pseudo-observation**.

![Five-dimensional state and matured-error update](diagrams/slide-2.png)

The second drawing preserves the historical ±0.02 heuristic. The published filter uses the scalar gain below. See [Understanding the Kalman filter](kalman-filter.md) for a worked example.

At origin $t$ emit $\hat y_{t+h|t}=w_t^-X_t+(1-w_t^-)S_t$. Then retrieve the components issued at $t-h$. With $e_{i,t}=f_{i,t-h}-y_t$, update $V_{i,t}=\lambda V_{i,t-1}+(1-\lambda)e_{i,t}^2$. These are uncentered error second moments. Set $V_{X,0}=V_{S,0}=0.1$, $P_{w,0}=0.01$. The first emission uses the prior. Each later processed origin adds $Q_w$ once, matching the archive even across gaps in future-origin records.

| Weight update | Equation |
|---|---|
| Target from matured errors | z = Vₛ / (Vₓ + Vₛ) |
| Scalar gain | g = P⁻ / (P⁻ + Rw) |
| Unconstrained update | u = w⁻ + g(z − w⁻) |
| Issued at the next origin | w⁺ = min(0.30, max(0, u)) |
| Posterior variance | P⁺ = (1 − g)P⁻ |

The CSV stores $w_t^+$ after assimilation. The emitted forecast uses $w_t^-$. Missing matured forecasts skip assimilation. Bias and trend multipliers are zero, forecast macro adjustment is off, and the 99-percentage-point step limit never binds in the verified replay. The weight-only implementation reproduces the active block of the model.

| Horizon | SAR prior | XGB prior | $Q_w$ | $R_w$ | $\lambda$ | Fixed XGB weight against RW |
|---|---:|---:|---:|---:|---:|---:|
| 1M | .95 | .05 | .00001 | 2 | .99 | .10 |
| 3M | .95 | .05 | .0001 | 2 | .90 | .15 |
| 6M | .80 | .20 | .001 | .5 | .90 | .15 |
| 12M | .80 | .20 | .00001 | 2 | .99 | 0 |

## Benchmarks and score

The random walk predicts $y_t$ at every horizon. For persistent yields, forecasting the level accurately requires extracting a change signal strong enough to improve on zero change. The fixed benchmark predicts $y_t+a_h(X_t-y_t)$. Distinguish the SARIMAX anchor of the Kalman combination from the last-observation anchor of the fixed benchmark.

$$
\mathrm{Score}_{m,h}=\frac1{11}\sum_j\sqrt{\frac1{T_h}\sum_t (f_{m,j,t,h}-y_{j,t+h})^2}.
$$

For comparison to benchmark $B$, form $d_t=\frac1{11}\sum_j(e_{K,j,t}^2-e_{B,j,t}^2)$. With $\hat\gamma_k=T^{-1}\sum_{t=k+1}^T(d_t-\bar d)(d_{t-k}-\bar d)$ use

$$
\hat L=\hat\gamma_0+2\sum_{k=1}^{h-1}(1-k/h)\hat\gamma_k,\qquad
DM=\bar d/\sqrt{\hat L/T},\qquad p=2\Phi(-|DM|).
$$

Negative DM favors Kalman. Overlapping multiweek targets motivate a HAC estimate. The statistic tests the date-level squared-loss differential. The displayed RMSE averages square roots across tenors, so the two summaries aggregate loss differently. P-values are two-sided, asymptotic and unadjusted for multiple comparisons.

## References

- Kalman (1960), *A New Approach to Linear Filtering and Prediction Problems*. [DOI](https://doi.org/10.1115/1.3662552)
- Bates and Granger (1969), *The Combination of Forecasts*. [DOI](https://doi.org/10.1057/jors.1969.103)
- Diebold and Mariano (1995), *Comparing Predictive Accuracy*. [DOI](https://doi.org/10.1080/07350015.1995.10524599)
- Newey and West (1987), *A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*. [DOI](https://doi.org/10.2307/1913610)
- Diebold and Li (2006), *Forecasting the Term Structure of Government Bond Yields*. [DOI](https://doi.org/10.1016/j.jeconom.2005.03.005)
- Hyndman and Athanasopoulos (2021), *Forecasting: Principles and Practice*, time series cross-validation. [Text](https://otexts.com/fpp3/tscv.html)
