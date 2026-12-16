# Numerical Optimization and Convergence Diagnostics

Large discrete-time hazard models expand each customer into many person-day observations. With L2-penalized logistic hazards and an unpenalized intercept, numerical optimization can affect estimated probabilities even when the scientific design is fixed. This appendix documents how incomplete convergence in an earlier sparse SAGA fit changed probability estimates in this project, how independent diagnostics detected the problem, and how a reduced-parameterization L-BFGS-B procedure restored first-order stationarity. Current scientific survival results use the corrected estimator ([survival results](../research/survival_results.md); [survival modeling](../methodology/survival_modeling.md)). Historical SAGA metrics are labeled as historical only.

## 1. Optimization problem

Person-period rows yield Bernoulli outcomes $y_i \in \{0,1\}$ with linear predictor $z_i = x_i^\top w + b$. The **unpenalized** negative log-likelihood contribution is $\operatorname{logaddexp}(0,z_i) - y_i z_i$. The objective actually minimized is

$$
J(w,b)
=
\sum_i
\bigl[\operatorname{logaddexp}(0,z_i) - y_i z_i\bigr]
+
\frac{\|w\|_2^2}{2C},
$$

with unpenalized intercept $b$ and inverse regularization strength $C > 0$. Gradients are

$$
g_b = \sum_i\bigl(\sigma(z_i) - y_i\bigr),
\qquad
g_w = X^\top\bigl(\sigma(z) - y\bigr) + w/C.
$$

Equivalently, a mean (per-row) objective scales both terms by $1/n$. No class weights or alternative losses are used. Designs are sparse; arithmetic uses float64.

## 2. Initial numerical symptoms

The original grid search used sklearn’s SAGA solver on the same scientific design. Independent post-fit evaluation of training objectives and gradients showed that several fits—especially L30 Logistic Full—were **not** accurate stationary points of $J$:

- Training designs have `r_known` identically one whenever remaining entitlement is always observed in the risk set, and the before/equals/after entitlement indicators sum to `r_known`.
- With an unpenalized intercept, a nonzero coefficient on a constant feature is a non-minimum-penalty representation of the same predictions.
- Illustrative L30 Full SAGA snapshot (historical): summed objective $J \approx 70{,}910$, intercept gradient $\approx 2{,}040$, feature-gradient infinity norm $\approx 10.6$ (dominated by `r_known`).

These symptoms concern **this** large sparse design and configuration. They do not imply that SAGA is generally unsuitable for logistic regression.

## 3. Independent convergence diagnostics

Diagnostics applied after fitting (and in the corrected pipeline) include:

- Finite objective and gradients.
- Relative intercept stationarity $|g_b| / n_{\mathrm{events}}$.
- Feature-gradient infinity norm $\|g_w\|_\infty$ in the optimized parameter space.
- Near-zero restored coefficient on dropped constant columns such as `r_known`.
- Training event balance $|\sum \widehat h - n_{\mathrm{events}}| / n_{\mathrm{events}}$.

Acceptance thresholds for the corrected grid were declared before inspecting validation candidates. All 16 corrected candidates passed.

## 4. Constant features and regularization geometry

Suppose a column $x_{ij} \equiv 1$ for all rows, with coefficient $w_j$, and an unpenalized intercept $b$. Predictions depend only on $b + w_j$. The L2 penalty charges $w_j^2 / (2C)$ while leaving $b$ free. At any stationary point of $J$, the minimum-penalty representation therefore sets $w_j = 0$ and absorbs the constant into $b$. A nonzero fitted $w_j$ with large $|g_{w_j}|$ is evidence that the optimizer has not reached the intended L2 optimum, even if predicted probabilities appear plausible.

The three entitlement timing indicators are linearly dependent with `r_known` when entitlement is always known; dropping the redundant all-ones column while retaining the three indicators (and the intercept) preserves the original dummy geometry of the scientific design.

## 5. Reduced parameterization

The corrected optimizer drops:

- All-ones columns (notably `r_known` when identically one).
- All-zero columns (e.g. unused missingness indicators).

Coefficients are mapped back to the full feature vocabulary with zeros in dropped positions. At the L2 optimum this is equivalent to optimizing the original design: predictions match the absorbed-intercept representation, and the penalty no longer charges a redundant constant direction. Parameterization maps are recorded with the corrected artifacts.

## 6. L-BFGS-B optimization

Each of the 16 landmark × specification × $C$ candidates is optimized with **L-BFGS-B** (analytical gradients; `maxiter=2000`; tight gradient/function tolerances; float64). Warm starts follow ascending $C$ **within** the corrected grid only. The primary pipeline does **not** require historical SAGA fitted objects or numerical-review outputs to produce current results ([reproducibility guide](../reproducibility.md)).

## 7. Numerical verification

Corrected selected models achieve relative event balance $\lesssim 10^{-6}$ and small stationarity residuals. Relative to historical SAGA snapshots at the same $C$:

| Model | Historical SAGA $J$ | Corrected $J$ | $\Delta J$ |
|---|---:|---:|---:|
| L30 Temporal ($C=0.01$) | 63,423.7 | 63,409.6 | −14 |
| L30 Full ($C=0.001$) | 70,910.4 | 67,199.0 | **−3,711** |
| L60 Temporal ($C=1.0$) | 35,350.1 | 35,347.0 | −3 |

Historical SAGA objectives in the table above are taken from independent summed-objective diagnostics on the original fitted coefficients (`objective_diagnostics.json` / corrected comparison artifacts). An earlier narrative table in the numerical-review write-up listed L60 Temporal $J_{\mathrm{sum}}\approx 35{,}501$; that figure is inconsistent with the authoritative diagnostic snapshot ($J_{\mathrm{sum}}=35{,}350.129\ldots$ $= \mathrm{NLL} + \mathrm{L2}$) and is treated as a reporting error.
| L60 Full ($C=1.0$) | 33,066.1 | 32,991.8 | −74 |

Synthetic tests cover finite-difference gradients, intercept-only balance, constant-column → zero coefficient, and summed versus averaged objective scaling.

## 8. Effect on predictive results

Selected $C$ values were **unchanged** after correction. Predictive ranking on validation Mean Daily Brier remained Full ≻ Temporal ≻ KM at both landmarks. Probability estimates nevertheless moved, especially for L30 Full:

| Model | Mean $\|\Delta \widehat S(\mathrm{H150})\|$ | Share $\|\Delta S\| > 1$ pp |
|---|---:|---:|
| L30 Temporal | 0.0015 | 0% |
| L30 Full | 0.0289 | 78.7% |
| L60 Temporal | 0.0006 | 0% |
| L60 Full | 0.0109 | 54.3% |

Compact original-versus-corrected validation metrics (historical SAGA vs corrected L-BFGS-B at the same $C$):

| Landmark | Model | Hist. MDB | Corr. MDB | Hist. AUC | Corr. AUC | Hist. gap (pp) | Corr. gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 | Temporal | 0.13808 | 0.13788 | 0.755 | 0.755 | −6.13 | −6.03 |
| L30 | Full | 0.12823 | **0.12770** | 0.775 | **0.781** | −5.31 | **−2.71** |
| L60 | Temporal | 0.10012 | 0.10015 | 0.666 | 0.668 | −6.31 | −6.34 |
| L60 | Full | 0.09206 | **0.09199** | 0.771 | **0.793** | −1.36 | **−0.73** |

Aggregate H150 calibration for Full improved materially at L30 and modestly at L60. H150 ECE remained large. Severe local errors—including L60 Full $r=0$ survival overprediction (≈ +22 pp) and opposite-signed errors among customers with identical observed features—**persisted**. Accurate optimization therefore changed scientific probability estimates and improved some aggregate diagnostics without removing model-form calibration failures.

## 9. Remaining statistical limitations

Restored stationarity does not imply well-calibrated individual probabilities, adequate representation of billing-cycle dynamics, or robustness to temporal shift. Soft L60 regularization boundaries ($C=1.0$ versus $0.1$ nearly tied on Mean Daily Brier) remain a model-selection limitation. No recalibration step was added. These issues are statistical, not evidence of residual optimizer failure in the corrected grid.

## 10. Reproducibility

```bash
uv run python scripts/run_m3_corrected.py
```

Optional historical comparison (requires preserved SAGA artifacts):

```bash
uv run python scripts/run_m3_corrected.py --compare-historical-only
```

Current results are those under `artifacts/m3_corrected/`. Historical SAGA aggregates under earlier artifact directories are retained for contrast only and are superseded for scientific use.
