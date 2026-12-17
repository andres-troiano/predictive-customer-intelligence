# Predicting Subscription Churn with Discrete-Time Survival Models

At early tenure landmarks, can subscription timing and customer history improve landmark-conditional forecasts of first acquisition-episode churn relative to a population Kaplan–Meier benchmark—and are the resulting probabilities reliable enough for downstream economic modeling? This chapter reports **final held-out** survival evaluation for the corrected discrete-time logistic hazards, with **development validation** results retained as explicitly labeled comparisons used for regularization selection. Methods are defined in [Discrete-Time Survival Modeling](../methodology/survival_modeling.md) and the [Temporal Evaluation Protocol](../methodology/evaluation_protocol.md). Descriptive retention context appears in [Customer Retention, Renewal Timing and Reactivation](retention_analysis.md). Monetary uses of survival probabilities are developed in [Customer Value Modeling](../methodology/customer_value_modeling.md) and [Early Customer Value Prediction](customer_value_results.md). Numerical optimization details appear in [Numerical Optimization and Convergence Diagnostics](../appendices/numerical_optimization.md).

**Held-out headline.** Full achieved the lowest Mean Daily Brier score at both landmarks, with bootstrap evidence supporting improvements over both Temporal and Kaplan–Meier. Temporal improved clearly over Kaplan–Meier at day 30, while the day-60 comparison was inconclusive (Mean Daily Brier improvement about 0.00020; nominal 95% CI [−0.00016, 0.00055]). Full H150 ROC AUC is about **0.81** at day 30 and **0.80** at day 60; the highest-risk 20% captures about **58%** (day 30) and **63%** (day 60) of day-150 first-churn events. Absolute probabilities **overstate churn**: Full signed H150 survival gaps are about **−10.2** and **−7.0** percentage points. The model ranks customers effectively, but its absolute survival probabilities require further calibration assessment before operational use.

## 1. Research questions

1. How much does subscription timing improve prediction over a landmark-conditional Kaplan–Meier benchmark?
2. How much additional information do plan, payment, and transaction history provide beyond timing?
3. Can the models identify customers with elevated H150 churn risk?
4. Are predicted survival probabilities sufficiently calibrated for plug-in customer-value calculations?

Answers below distinguish **discrimination**, **probability accuracy** (Brier), **calibration-in-the-large**, **ranking utility**, and **downstream monetary use**.

## 2. Final held-out survival evaluation

| Item | Specification |
|---|---|
| Held-out acquisitions | 2016-07-01 – 2016-09-30; observation end 2017-03-31 |
| Final refit | Pooled initial train ∪ validation; frozen hyperparameters |
| Landmarks | Day 30 and day 60 (inclusive-active first-episode risk sets) |
| Horizon | H150 from acquisition; residual grids include day 0 |
| Models | Train-fitted KM; Logistic Temporal; Logistic Full |
| Prediction freeze | Outcome-blind scoring before labels were joined |

Held-out risk-set sizes and terminal outcomes:

| Landmark | $N$ (risk set) | H150 events | Event rate | Day-0 events |
|---|---:|---:|---:|---:|
| L30 | 79,506 | 16,894 | 21.2% | 5,864 |
| L60 | 71,523 | 8,574 | 12.0% | 414 |

### 2.1 Probability scores and discrimination

| Landmark | Model | Mean Daily Brier | H150 Brier | H150 ROC AUC | Mean predicted $S(\mathrm{H150})$ | Observed $S(\mathrm{H150})$ | Gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 | KM | 0.1311 | 0.1718 | 0.500 | 0.7209 | 0.7875 | −6.67 |
| L30 | Temporal | 0.1176 | 0.1618 | 0.748 | 0.6828 | 0.7875 | −10.47 |
| L30 | Full | **0.1007** | **0.1365** | **0.810** | 0.6859 | 0.7875 | **−10.16** |
| L60 | KM | 0.0696 | 0.1080 | 0.500 | 0.8300 | 0.8801 | −5.01 |
| L60 | Temporal | 0.0694 | 0.1077 | 0.683 | 0.8054 | 0.8801 | −7.47 |
| L60 | Full | **0.0629** | **0.0968** | **0.795** | 0.8101 | 0.8801 | **−7.00** |

Signed gap = mean predicted survival − observed survival (percentage points). Negative values indicate underprediction of survival (overprediction of cumulative churn).

Paired customer bootstraps (10,000 replicates) for Mean Daily Brier improvements favor Full over Temporal and Full over KM at both landmarks; Temporal over KM is clear at day 30 and inconclusive at day 60. Point-estimate rankings (Full lowest Mean Daily Brier in the table) are not by themselves the same as those bootstrap-supported comparisons.

### 2.2 Ranking utility

H150 capture among highest predicted cumulative-churn risk (fractional tie handling within tied scores):

| Landmark | Model | Capture @10% | Capture @20% | Lift @20% |
|---|---|---:|---:|---:|
| L30 | Temporal | 25.2% | 50.4% | 2.52 |
| L30 | Full | 29.8% | **58.3%** | 2.92 |
| L60 | Temporal | 20.6% | 43.1% | 2.16 |
| L60 | Full | 33.9% | **62.8%** | 3.14 |

Random targeting has capture equal to the budget fraction. These figures measure **predictive concentration**, not causal treatment effects.

![Held-out H150 ranking (churn capture at supported budgets) and calibration (predicted versus observed survival) for the Full survival model.](../figures/survival_ranking_calibration_heldout.png)

*Left: ranking via H150 churn capture versus a random budget reference. Right: calibration-in-the-large for H150 survival; gap = predicted − observed survival (negative implies overpredicted churn). Complementary day-60 churn rates are about 19% predicted versus 12% observed.*

### 2.3 Calibration limits and entitlement bands

Discrimination and calibration answer different questions. Full ranks well while assigning poorly scaled absolute probabilities on held-out data. Ranking remains useful for prioritizing risk; absolute survival rates still need further calibration assessment before plug-in economic use.

**Full model, H150:**

| Landmark | Aggregate gap (pp) | $r=1$–$7$ share of risk set | $r=1$–$7$ share of aggregate signed gap |
|---|---:|---:|---:|
| L30 | −10.16 | **30.2%** | ≈ **70.2%** |
| L60 | −7.00 | **54.9%** | ≈ **70.2%** |

Population share and gap contribution must not be conflated. The band contribution and the validation-to-held-out gap decomposition (composition versus within-band change) are **post-hoc / exploratory** diagnostics: within-band changes—especially higher observed survival on held-out—dominate composition shifts under a symmetric decomposition, but the fitting population and evaluation period both changed, so the split is not a causal identification of drift.

Expiration-at-landmark ($r=0$) subgroups remain scientifically important: day-zero events are retained in the residual grid, and local gaps can differ sharply from the aggregate. Prefer Full curves as **relative risk** inputs with explicit calibration caveats for any economic plug-in use.

## 3. Development validation (selection cohort)

Validation informed regularization selection and is **not** independent confirmatory evidence. Figures below are **validation** graphics.

| Landmark | Train $N$ | Val $N$ | Val event rate | Day-0 events (val) |
|---|---:|---:|---:|---:|
| L30 | 50,210 | 62,973 | 27.4% | 4,326 |
| L60 | 43,008 | 55,224 | 17.2% | 903 |

Selected inverse regularization strengths $C$:

| Landmark | Temporal $C$ | Full $C$ |
|---|---:|---:|
| L30 | 0.01 | 0.001 |
| L60 | 1.0 | 1.0 |

Primary **validation** metrics (corrected aggregates):

| Landmark | Model | Mean Daily Brier | Brier skill vs KM | H150 ROC AUC | H150 gap (pp) | H150 ECE |
|---|---|---:|---:|---:|---:|---:|
| L30 | KM | 0.15587 | — | 0.500 | −1.24 | 0.012 |
| L30 | Temporal | 0.13788 | 0.115 | 0.755 | −6.03 | 0.176 |
| L30 | Full | **0.12770** | **0.181** | **0.781** | **−2.71** | **0.115** |
| L60 | KM | 0.10221 | — | 0.500 | +0.45 | 0.004 |
| L60 | Temporal | 0.10015 | 0.020 | 0.668 | −6.34 | 0.150 |
| L60 | Full | **0.09199** | **0.100** | **0.793** | **−0.73** | **0.097** |

Validation Full gaps were modest in aggregate; held-out gaps are substantially larger. On validation Mean Daily Brier, Full ranked ahead of Temporal, which ranked ahead of KM—point estimates used for selection, not confirmatory held-out inference.

![Daily Brier scores after the day-30 landmark for Kaplan–Meier, Logistic Temporal, and Logistic Full.](../figures/daily_brier_l30.png)

*Validation only. Full stays below Temporal and KM across residual days after the day-30 landmark.*

![Daily Brier scores after the day-60 landmark for Kaplan–Meier, Logistic Temporal, and Logistic Full.](../figures/daily_brier_l60.png)

*Validation only. The Full–Temporal gap is smaller than at day 30; KM remains highest.*

![Predicted and observed mean survival curves after day 30 for the nested models.](../figures/predicted_observed_survival_l30.png)

*Validation only. Predicted curves lie below observed survival for the logistic models, indicating overpredicted cumulative churn.*

![H150 risk capture and lift by targeted fraction at day 30 (Logistic Full).](../figures/risk_capture_h150_l30.png)

*Validation only. Capture rises above the random diagonal; lift is highest at the smallest targeting fractions.*

![H150 risk capture and lift by targeted fraction at day 60 (Logistic Full).](../figures/risk_capture_h150_l60.png)

*Validation only. Day-60 capture @20% is about 50.7% under Full—lower than the held-out figure above.*

Validation capture @20%: about **44.5%** (day 30) and **50.7%** (day 60) under Full—lower than the held-out captures above, under different populations and fitted models.

![H150 reliability diagrams at day 30 for Logistic Temporal and Logistic Full.](../figures/reliability_h150_l30.png)

*Validation only. Points depart from the diagonal, especially in higher predicted-risk bins.*

![Signed survival calibration gap over residual time at day 30.](../figures/calibration_gap_over_time_l30.png)

*Validation only. The signed gap varies with residual time rather than staying constant after the landmark.*

**Validation remaining-entitlement subgroups (Full, H150 gap in pp):**

| Landmark | Subgroup | $N$ | Signed gap (pp) |
|---|---|---:|---:|
| L30 | $r=0$ | 12,489 | −3.23 |
| L30 | $r \in [1,30]$ | 27,324 | −0.31 |
| L60 | $r=0$ | 3,159 | **+22.41** |
| L60 | $r \in [1,30]$ | 36,397 | −1.89 |

Local failures (especially day-60 $r=0$ on validation) and tied feature-pattern errors show that small aggregate gaps can coexist with severe local miscalibration. Paired validation bootstraps (1,000 replicates) for Mean Daily Brier improvements exclude zero for Full over Temporal and Full over KM at both landmarks.

## 4. Implications for customer-value modeling

Strong ranking and improved Brier scores do **not** automatically justify plugging absolute survival estimates into customer-value formulas.

- Local and aggregate miscalibration can distort expected remaining tenure.
- First-episode survival ignores reactivation and later episodes that still generate recorded payments ([retention analysis](retention_analysis.md)).
- Plan and price changes after the landmark are not known at prediction time; survival curves do not encode payment timing or amount paths.
- The survival horizon is H150; the monetary horizon is H180. Survival-conditioned monetary models use H150 scenario probabilities without extrapolating survival beyond that grid ([customer value modeling](../methodology/customer_value_modeling.md)).
- Improved survival probability scores need not improve monetary MSE once scenario regressions and cross terms enter ([customer value results](customer_value_results.md)).

## 5. Limitations

- Held-out evaluation uses one acquisition window; customer bootstrap intervals do not quantify future temporal uncertainty.
- Validation informed hyperparameter selection; validation and held-out use differently fitted models (development fits versus pooled final refit).
- Additive log-odds, time-constant customer effects, and limited representation of future billing dynamics constrain the specification.
- No probability recalibration was applied.
- Daily Brier, survival-curve, risk-capture, and reliability graphics in §3 remain **validation** selection-cohort figures. The held-out ranking and calibration juxtaposition above uses frozen aggregates only.
