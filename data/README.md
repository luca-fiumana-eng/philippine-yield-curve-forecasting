# Data dictionary and provenance

All data used in this project were obtained from public sources. No sensitive data are shared. Public-source provenance is stated by the project author. The supplied files lack original provider URLs, series identifiers, release vintages and redistribution terms for individual series. The code license covers the software.

The workbook contains 973 Sunday observations from 2007-03-25 through 2025-11-09. Date indexes the eleven PH government yields in percent and six macro series described in the methodology. Validation contains 17,303 historical rows. The test export contains 7,843 scored rows and 1,210 forward-only rows. Historical target dates end on 2021-12-26 and 2025-11-09 respectively.

Each split contains the exact prediction, weight and configuration exports. Join on date, tenor and horizon_m. The date is the forecast origin. y_true is the yield at origin + horizon. y_pred_xgb and y_pred_sar are archived component forecasts. y_pred_kalman is the reference emission. is_future identifies projections without outcomes in the archive. w_xgb and w_sar are complementary post-update weights. Config rows specify horizon-specific process noise, observation noise, bounds and inactive branch parameters.

The standalone model exports were previously cross-checked against the component columns. The long files contain the common origins needed for fusion. The supplied macro forecast workbook is unnecessary for the final model. Fixed publication lags do not establish that historical macro revisions were available in real time.
