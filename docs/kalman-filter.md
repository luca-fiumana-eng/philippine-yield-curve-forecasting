# Understanding the Kalman filter

## A train in fog

Imagine a train whose last position and speed are known approximately. Speed and elapsed time give a predicted position. A trackside sensor then reports a slightly different position. How far should the estimate move toward the sensor? The answer depends on how uncertain each source is. This train example follows the author's *Adaptive Fusion Kalman Filter* notes. The final section connects the idea to the published yield model.

## One observation, step by step

Suppose the predicted position is 100 m, with standard deviation 2 m. The sensor reports 103 m, with standard deviation 1 m. Assume independent, unbiased errors and a sensor that measures position directly. The filter uses **variances** (squared standard deviations).

| Quantity | Calculation | Interpretation |
|---|---|---|
| Prior variance | P⁻ = 2² = 4 m² | Uncertainty before the reading |
| Sensor variance | R = 1² = 1 m² | Noise in the measurement |
| Innovation | 103 − 100 = 3 m | Unexpected part of the reading |
| Gain | K = 4 / (4 + 1) = 0.8 | Fraction of the innovation to accept |
| Updated position | 100 + 0.8 × 3 = 102.4 m | Best linear estimate under the assumptions |
| Updated variance | P⁺ = (1 − 0.8) × 4 = 0.8 m² | Remaining uncertainty about position |

A noisier sensor gives a smaller gain. For example, with R = 16 m² the same reading moves the estimate only 0.6 m. The gain depends on uncertainty before seeing the reading.

## Several state variables

Let **x** contain position and speed. **F** advances the state one time step. **H** maps the state to the quantity the sensor measures. For a position sensor, H = [1, 0]. **P** stores variances on its diagonal and covariances elsewhere. If position and speed errors covary, a position reading can also change the estimated speed.

| Step | Equation | What it does |
|---|---|---|
| Predict the state | x⁻ = F x⁺ₚᵣₑᵥ | Move the previous estimate forward |
| Predict uncertainty | P⁻ = F P⁺ₚᵣₑᵥ Fᵀ + Q | Add uncertainty from unmodeled motion |
| Compute innovation | v = y − H x⁻ | Compare observed and expected sensor readings |
| Innovation covariance | S = H P⁻ Hᵀ + R | Combine prediction and sensor uncertainty |
| Compute gain | K = P⁻ Hᵀ S⁻¹ | Translate a measurement error into a state correction |
| Correct state | x⁺ = x⁻ + K v | Assimilate the reading |
| Correct uncertainty | P⁺ = (I − K H) P⁻ | Carry the posterior uncertainty into the next step |

Here ⁻ means *before* assimilation and ⁺ means *after*. Q is process-noise covariance, R is measurement-noise covariance, I is the identity matrix and ᵀ denotes transpose. The classical linear Gaussian filter gives the conditional mean under a correctly specified model with independent process and observation noise. That guarantee does not automatically extend to an estimated, clipped forecast-combination weight.

## How this project uses the idea

There are two updates. The **yield measurement** observes the level through H = [1, 0, 0, 0, 0]. The **weight update** uses a unitless performance signal from matured forecast errors. The model tracks five state variables, while the verified forecast combines the two component forecasts using only the issued weight.

1. At week t, issue w × XGBoost + (1 − w) × SARIMAX for week t + h.
2. Once the yield for week t is available, retrieve the component forecasts issued at week t − h. Square each error and update its moving average: V ← λV + (1 − λ)e².
3. Compute the target XGBoost share z = Vₛ / (Vₓ + Vₛ). A smaller XGBoost error second moment raises z.
4. Calculate g = P⁻ / (P⁻ + Rw), move the weight by g(z − w), bound the result between 0 and 0.30, and update P⁺ = (1 − g)P⁻. The revised weight becomes available for the next forecast.

**Illustrative weight update.** With w = 0.20, Vₓ = 0.12 and Vₛ = 0.08, the target share is 0.40. With P⁻ = 0.02 and Rw = 0.5, the gain is about 0.0385 and the next weight is about 0.2077. The gain governs how fast the filter learns; the weight governs how much XGBoost contributes to the forecast. Weight variance describes uncertainty in this internal update. Yield prediction intervals would require a separate forecast-error model.

The [technical specification](methodology.md) gives the transition matrix, both original diagrams, fitted configurations and evaluation protocol. The diagrams and the author's PDF describe an earlier fixed-step rule. The equations above describe the archived forecasts.
