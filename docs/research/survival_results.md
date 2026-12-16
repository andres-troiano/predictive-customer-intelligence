# Predicting Subscription Churn with Discrete-Time Survival Models

At early tenure landmarks, can subscription timing and customer history improve landmark-conditional forecasts of first acquisition-episode churn relative to a population Kaplan–Meier benchmark—and are the resulting probabilities reliable enough for downstream economic modeling? This chapter reports **development validation** results for the corrected L-BFGS-B discrete-time logistic hazards. Methods are defined in [Discrete-Time Survival Modeling](../methodology/survival_modeling.md) and the [Temporal Evaluation Protocol](../methodology/evaluation_protocol.md). Descriptive retention context appears in [Customer Retention, Renewal Timing and Reactivation](retention_analysis.md). Numerical optimization details appear in [Numerical Optimization and Convergence Diagnostics](../appendices/numerical_optimization.md).

**Main findings.** At both L30 and L60, Logistic Full improves Mean Daily Brier score over Logistic Temporal, which in turn improves over Kaplan–Meier; paired customer-level bootstrap intervals exclude zero for the primary contrasts. Full models achieve H150 ROC AUC ≈ 0.78–0.79 and capture about 44–51% of H150 churn events among the highest-risk 20% of customers. Aggregate H150 survival calibration gaps for Full are modest (−2.71 pp at L30; −0.73 pp at L60), yet local calibration remains poor (H150 ECE ≈ 0.115 and 0.097), with severe opposite-signed subgroup and tied-pattern errors—including ≈ +22 pp survival overprediction for L60 customers with remaining entitlement $r=0$. These are validation results used for regularization selection, not held-out generalization.

## 1. Research questions and main findings

1. How much does subscription timing improve prediction over a landmark-conditional Kaplan–Meier benchmark?
2. How much additional information do plan, payment, and transaction history provide beyond timing?
3. Can the models identify customers with elevated H150 churn risk?
4. Are predicted survival probabilities sufficiently calibrated for plug-in customer-value calculations?

Answers are summarized above and detailed below. All predictive metrics use the **corrected** experiment; historical SAGA fits are not current performance ([numerical appendix](../appendices/numerical_optimization.md)).

## 2. Development evaluation design

| Item | Specification |
|---|---|
| Training acquisitions | 2015-01-01 – 2015-04-30; observation cutoff 2015-11-01 |
| Validation acquisitions | 2015-11-01 – 2015-12-31; observation cutoff 2016-07-01 |
| Landmarks | L30 and L60 (inclusive-active first-episode risk sets) |
| Horizon | H150 from acquisition; residual grids $d=0,\ldots,120$ (L30) and $0,\ldots,90$ (L60) |
| Models | Train-only KM; Logistic Temporal; Logistic Full |
| Selection | Lowest validation Mean Daily Brier; ties → smaller $C$ |
| Held-out | Unused for selection or reporting here |

Validation risk sets and complete H150 follow-up:

| Landmark | Train $N$ (usable) | Train events | Val $N$ (usable) | Val events | Val event rate | Day-0 events (val) |
|---|---:|---:|---:|---:|---:|---:|
| L30 | 50,210 | 14,363 | 62,973 | 17,231 | 27.4% | 4,326 |
| L60 | 43,008 | 7,202 | 55,224 | 9,495 | 17.2% | 903 |

Under these historical cutoffs, every eligible development customer has complete H150 follow-up (`event_free_h150` or `confirmed_event` only). Raw metric levels at L30 and L60 are **not** comparable: residual grids, risk sets, and event timing differ. Landmark comparisons do not establish that one landmark is intrinsically superior.

## 3. Benchmark and model comparison

Selected inverse regularization strengths $C$ (unchanged from the historical grid under corrected optimization):

| Landmark | Temporal $C$ | Full $C$ |
|---|---:|---:|
| L30 | 0.01 | 0.001 |
| L60 | 1.0 | 1.0 |

Primary validation metrics (corrected aggregates; rounded for presentation):

| Landmark | Model | Mean Daily Brier | Brier skill vs KM | H150 ROC AUC | H150 gap (pp) | H150 ECE |
|---|---|---:|---:|---:|---:|---:|
| L30 | KM | 0.15587 | — | 0.500 | −1.24 | 0.012 |
| L30 | Temporal | 0.13788 | 0.115 | 0.755 | −6.03 | 0.176 |
| L30 | Full | **0.12770** | **0.181** | **0.781** | **−2.71** | **0.115** |
| L60 | KM | 0.10221 | — | 0.500 | +0.45 | 0.004 |
| L60 | Temporal | 0.10015 | 0.020 | 0.668 | −6.34 | 0.150 |
| L60 | Full | **0.09199** | **0.100** | **0.793** | **−0.73** | **0.097** |

Signed H150 gap $=$ mean predicted survival − observed survival (percentage points). Negative values indicate underprediction of survival (overprediction of cumulative churn).

**Interpretation.** Timing features alone improve L30 Mean Daily Brier substantially over KM (skill ≈ 0.12) but only modestly at L60 (skill ≈ 0.02). Customer history adds a further Mean Daily Brier reduction of about 0.010 at L30 and 0.008 at L60 relative to Temporal, with larger gains in H150 discrimination—especially at L60, where Full AUC rises from 0.668 (Temporal) to 0.793.

## 4. Survival prediction accuracy

![Daily Brier scores after the L30 landmark for Kaplan–Meier, Logistic Temporal, and Logistic Full.](../figures/daily_brier_l30.png)

![Daily Brier scores after the L60 landmark for Kaplan–Meier, Logistic Temporal, and Logistic Full.](../figures/daily_brier_l60.png)

Daily Brier curves preserve billing-aligned steps: prediction error jumps where event mass concentrates. Full remains below Temporal and KM across most residual days at both landmarks.

![Predicted and observed mean survival curves after L30 for the nested models.](../figures/predicted_observed_survival_l30.png)

Mean predicted Full survival tracks observed survival more closely than Temporal at longer residual ages, consistent with the smaller aggregate H150 gap (−2.71 pp versus −6.03 pp at L30). Aggregate closeness does not imply local reliability (Section 6).

## 5. Discrimination and risk stratification

H150 ROC AUC uses cumulative churn risk $1-\widehat S(D)$. Full discrimination is useful for ranking (≈ 0.78–0.79). Risk capture among highest-predicted-risk fractions:

| Landmark | Model | Capture @5% | @10% | @20% | Lift @20% |
|---|---|---:|---:|---:|---:|
| L30 | Full | 0.114 | 0.228 | **0.445** | 2.22 |
| L60 | Full | 0.144 | 0.282 | **0.507** | 2.53 |

Capture and lift target the highest predicted cumulative-churn risk. When several customers share an identical risk score that straddles a targeting budget, the implementation allocates the remaining budget **fractionally within the tied group** (expected random allocation within ties). Outcomes are never used to break ties. Reported capture values are rounded to three decimals from full-precision aggregates (L30 Full @10% $= 0.227804\ldots$).

![H150 risk capture and lift by targeted fraction at L30 (Logistic Full).](../figures/risk_capture_h150_l30.png)

![H150 risk capture and lift by targeted fraction at L60 (Logistic Full).](../figures/risk_capture_h150_l60.png)

**Business reading.** If outreach capacity were limited to the highest-risk fifth of the inclusive-active validation population, about **44.5%** of H150 first-churn events at L30 and **50.7%** at L60 fall in that fifth under Full rankings (versus 20% under random targeting). This is a statement about **predictive concentration**, not about causal treatment effects. Contacting those customers would not necessarily prevent the corresponding fraction of churn events; no revenue, savings, ROI, or uplift is claimed.

## 6. Calibration and probability reliability

Discrimination and calibration answer different questions. A model can rank well while assigning poorly scaled probabilities.

![H150 reliability diagrams at L30 for Logistic Temporal and Logistic Full.](../figures/reliability_h150_l30.png)

![Signed survival calibration gap over residual time at L30.](../figures/calibration_gap_over_time_l30.png)

At H150, Full aggregate gaps are small relative to Temporal, yet **expected calibration error** remains large (0.115 at L30; 0.097 at L60), and maximum absolute reliability-bin gaps exceed 0.30. Small aggregate errors can therefore coexist with substantial local errors.

**Remaining-entitlement subgroups (validation Full, H150 survival gap in pp):**

| Landmark | Subgroup | $N$ | Signed gap (pp) |
|---|---|---:|---:|
| L30 | $r=0$ (expiration on landmark) | 12,489 | −3.23 |
| L30 | $r \in [1,30]$ | 27,324 | −0.31 |
| L60 | $r=0$ | 3,159 | **+22.41** |
| L60 | $r \in [1,30]$ | 36,397 | −1.89 |

Positive gaps overpredict survival. The L60 $r=0$ group is a clear local failure: mean predicted survival exceeds observed survival by about 22 percentage points despite near-zero aggregate Full gap overall.

**Tied observed feature patterns.** Many validation customers share identical observed covariate values and therefore receive identical predicted survival curves. Empirically, some of these groups show large underprediction of survival and others large overprediction (opposite signs), including corrected gaps on the order of −22 pp and +70 pp in selected L30 Full groups. Identical patterns restrict within-group distinguishability; they do not by themselves imply miscalibration. The observed errors are empirical findings under the fitted specification, not a mechanical necessity of ties alone.

## 7. Subscription timing and subgroup diagnostics

Prespecified validation slices (acquisition month, plan duration, auto-renew, structured-comparator eligibility) preserve the ranking Full ⪰ Temporal ⪰ KM on Mean Daily Brier in most cells. Absolute gaps vary with composition: for example, L30 Full H150 gaps differ between November (−0.8 pp) and December (−4.9 pp) validation acquisitions. Temporal models remain poorly calibrated at longer residual days relative to Full. These are association diagnostics under chronological shift, not evidence that plan type causes retention.

## 8. Statistical uncertainty

Paired customer-level bootstrap of Mean Daily Brier **improvements** (1,000 replicates; seed 20251215; same customers across models within landmark):

| Contrast | L30 point | L30 95% CI | L60 point | L60 95% CI |
|---|---:|---|---:|---|
| Temporal over KM | 0.0180 | [0.0172, 0.0189] | 0.0021 | [0.0015, 0.0026] |
| Full over KM | 0.0282 | [0.0270, 0.0294] | 0.0102 | [0.0094, 0.0111] |
| Full over Temporal | 0.0102 | [0.0093, 0.0110] | 0.0082 | [0.0074, 0.0089] |

Intervals are conditional on the fitted selected models and the validation sample design. They do **not** account for hyperparameter selection variability, model refitting, or future temporal distribution shifts.

## 9. Implications for customer-value modeling

Strong ranking and improved Brier scores do **not** automatically justify plugging absolute survival estimates into customer-value formulas.

- Local miscalibration (ECE, $r=0$ at L60, tied feature groups) can distort expected remaining tenure.
- First-episode survival ignores reactivation and later episodes that still generate recorded payments ([retention analysis](retention_analysis.md)).
- Plan and price changes after the landmark are common; survival curves do not encode payment timing or amount paths.
- The survival horizon is H150; the planned monetary horizon is H180. Extrapolation beyond validated residual grids is unsupported.
- Structured monthly-plan comparator eligibility shares the survival risk set but requires identical customer populations for competing monetary models ([evaluation protocol](../methodology/evaluation_protocol.md)).

Prefer Full curves as **relative risk** inputs with explicit calibration caveats until monetary models are built and evaluated on mature labels.

## 10. Limitations and remaining evaluation

- Results are **validation** performance; validation already informed $C$ selection.
- Final refit on train∪validation and held-out scoring remain pending; no held-out outcomes were used to choose the reported models.
- Additive log-odds, time-constant customer effects, and limited representation of future billing dynamics constrain the specification ([survival modeling](../methodology/survival_modeling.md)).
- No probability recalibration was applied in this study.
- Numerical correction restored optimization integrity but did not remove local calibration failures ([numerical appendix](../appendices/numerical_optimization.md)).
