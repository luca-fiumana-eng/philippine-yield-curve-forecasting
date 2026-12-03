**Data disclosure. All data used in this project were obtained from public sources. No sensitive data are shared.**

# Forecasting the Philippine government yield curve

Can a small, time-varying allocation to a macroeconomic forecast improve on carrying today's yield forward? This study forecasts 11 Philippine government maturities from one month to twenty years, every week, at four horizons. A scalar Kalman update learns the XGBoost share of a combination with SARIMAX from forecasts whose outcomes have matured.

Across the four test horizons the combination reduces mean tenor RMSE relative to the random walk by **1.8%, 2.7%, 7.5% and 5.0%**. All four two-sided DM p-values exceed 0.05. At one month the simpler fixed blend has the lowest RMSE and the paired loss comparison favors it (p = 0.0061). This study measures yield forecast errors in percentage points. It does not evaluate trading returns.

![Weekly yield data and test window](reports/figures/yield-curves.png)

## Model and evaluation

For an origin *t*, the reference forecast is the weighted sum of XGBoost and SARIMAX. The filter emits the forecast, then assimilates component errors from the origin exactly *h* weeks earlier. XGBoost predicts levels from macro features. SARIMAX uses the history of the individual tenor. Bias, trend and forecast-macro corrections contribute zero to the final emission.

![Original engineering schematic showing the development architecture](docs/diagrams/slide-1.png)

Start with [Understanding the Kalman filter](docs/kalman-filter.md) for the intuition, equations and a worked example. The original drawing includes optional branches disabled in the reported forecast.

The [technical specification](docs/methodology.md) includes both engineering schematics, the state transition and observation matrices, scalar weight update, initialization, clipping, calendar timing, benchmark definitions and HAC estimator. The [data dictionary](data/README.md) defines each input and its provenance.

The author selected parameters in 2014–2021 and reports one initial inspection of the original 2022–2025 holdout. The frozen scorecard uses common origins and complete eleven-tenor panels. Shorter horizons have more matured targets. The averages below give each tenor equal weight.

| Split | Horizon | Origins | RW | Fixed | SARIMAX | XGBoost | Kalman | DM p vs RW | DM p vs fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1M |413|.3949|.3862|.3948|.7159|.3856|.077|.814|
| Validation | 3M |404|.7004|.6839|.7012|1.0224|.6779|.166|.478|
| Validation | 6M |391|1.0095|.9959|1.0094|1.4963|.9955|.305|.965|
| Validation | 12M |365|1.4478|1.4478|1.4479|2.0691|1.4286|.536|.536|
| Test | 1M |198|.3001|.2915|.3025|.5489|.2947|.351|.006|
| Test | 3M |189|.6016|.5764|.6033|.7182|.5851|.278|.273|
| Test | 6M |176|.8903|.8389|.8926|.9381|.8238|.150|.304|
| Test | 12M |150|1.2440|1.2440|1.2463|1.2723|1.1822|.162|.162|

![RMSE by model and horizon](reports/figures/rmse.png)
![Tenor-level gains against random walk](reports/figures/tenor-gain.png)

| Test diagnostic | 1M | 3M | 6M | 12M |
|---|---:|---:|---:|---:|
| Mean XGBoost weight at emission | .136 | .192 | .265 | .238 |
| Emissions at the 0.30 cap | 0.0% | 3.3% | 47.8% | 16.7% |

![Issued weights](reports/figures/issued-weights.png)
![Cumulative squared loss](reports/figures/cumulative-loss.png)
![Forecasts at realization dates](reports/figures/realizations.png)
![DM inference](reports/figures/dm.png)

## Lessons learned

- Updating a weight with the target of the forecast being issued leaks future information. A regression test perturbs that target and verifies invariance through its maturity date.
- Join macro features by calendar date, map columns explicitly and include the origin observation in SARIMAX history before taking step *h*. These address positional alignment, mapping and off-by-one defects encountered during development.
- The author discarded a retraining run where XGBoost RMSE was roughly 0.33 against a random-walk RMSE near 0.89. This triggered a leakage investigation. Archived components are the reproducibility reference. The suspicious result is excluded.
- Author-reported ablations favored disabling bias, trend, macro correction and the tight step clamp. Experiments on changes in yields showed no clear signal beyond 1M. Numeric per-switch ablation exports were unavailable for the scorecard.
- A [validation-only cross-moment experiment](docs/experiments.md) improved 12M slightly and worsened the other three horizons. The benchmark specification remains the original Kalman.

## Limitations and next steps

The holdout includes the 2022 rate shock and ends on 9 November 2025. At 12M there are 150 overlapping weekly forecasts and the first test outcome matures in January 2023. Eleven correlated tenors do not yield eleven independent replications. The 6M weight frequently hits its cap. Longer prospective evaluation and dated macro vintages would help assess regime sensitivity and real-time availability. Any redesign informed by this holdout needs fresh prospective evidence.

## Reproduce

From the repository root, using Python 3.10 or later:

```bash
python -m venv .venv
# Activate the environment, then run:
python -m pip install -e .
python -m unittest discover -s tests -v
python -m ph_yields.cli
```

The command verifies all archived emissions and post-update weights, checks target dates against Excel, writes full-precision tables and regenerates seven figures. It uses no external services. For exploratory refits install `python -m pip install -e ".[refit]"` and use `ph_yields.base_models.refit_at`; fresh fits are version-sensitive and are outside the archive parity guarantee.

| Location | Contents |
|---|---|
| `src/ph_yields/` | Data alignment, optional refits, active Kalman block, inference, plots and command-line replay |
| `notebooks/` | Executable walkthrough using the same functions as the CLI |
| `data/` | Weekly levels, frozen components, post-update weights and parameters |
| `docs/` | Model equations, source schematics and validation experiment |
| `reports/tables/`, `reports/figures/` | Full-precision results and generated figures |
| `tests/`, `.github/workflows/` | Local regression checks and CI replay |
