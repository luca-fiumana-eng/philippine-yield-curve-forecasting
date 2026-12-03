# Validation-only change to the weight target

With $C_t=\lambda C_{t-1}+(1-\lambda)e_Xe_S$, initialize $C_0=0$ and use $z=(V_S-C)/(V_X+V_S-2C)$. This minimizes the estimated quadratic loss of the unconstrained two-forecast combination. Keep the original gain, prior, final clip, EWMA decay and emission order. Skip an update if component disagreement is numerically negligible. Run the variant on 2014–2021 only.

| Horizon | RW | Original Kalman | Cross-moment Kalman |
|---|---:|---:|---:|
| 1M | .3949 | .3856 | .3863 |
| 3M | .7004 | .6779 | .6828 |
| 6M | 1.0095 | .9955 | .9969 |
| 12M | 1.4478 | 1.4286 | 1.4276 |

The gain at 12M is 0.0011 percentage points. The other three horizons deteriorate. Retain the original specification. Further research could compare a Kalman-weighted RW/XGBoost combination with the fixed blend on the same components. Register the specification before scoring newly matured outcomes.
