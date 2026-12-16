# Temporal Evaluation Protocol

At fixed ages after acquisition, the project asks two related questions: how likely is first-episode churn over the remaining days through day 150, and—separately, as a planned extension—what total monetary amount of remaining eligible payments is recorded through day 180. This chapter states the experimental rules that make those questions well-defined: temporal partitions, landmarks and horizons, survival and monetary estimands, information availability, and metrics. Population and payment definitions appear in [Data Sources and Analytical Population](data_and_population.md); lifecycle and churn definitions appear in [Subscription Lifecycle Reconstruction](subscription_lifecycle.md); discrete-time model mathematics appear in [Discrete-Time Survival Modeling](survival_modeling.md).

The protocol distinguishes **completed development evaluation** (training and validation under historical cutoffs) from **planned final held-out evaluation**. Held-out outcome distributions are reserved and are not reported here.

## 1. Prediction objectives

### 1.1 Survival

At landmark age $L \in \{30, 60\}$ days after acquisition date $A$, among customers in the inclusive-active first-acquisition-episode risk set, predict the distribution of residual time to first **effective** churn of the acquisition episode. Primary evaluation uses horizon **H150** measured from acquisition.

This is a **conditional-on-risk-set** estimand, not a marginal survival curve over the full analytical population.

### 1.2 Remaining payments (planned monetary modeling)

At the same landmarks, for mature customers, predict **remaining recorded eligible payments** through **H180** from acquisition. Churned and reactivated customers remain in the monetary evaluation population. Survival and monetary objectives share landmarks and information rules but use different eligibility filters and targets.

### 1.3 Prediction unit

The prediction unit is a customer at a specified landmark: key $(\texttt{msno}, L)$.

Date convention: inclusive calendar dates; end-of-day state after same-day ordered events ([lifecycle chapter](subscription_lifecycle.md)).

## 2. Temporal partitions

Acquisitions are partitioned by acquisition date. Partition membership does not overlap across initial train, validation, and held-out.

| Stage | Acquisition window (inclusive) | Use |
|---|---|---|
| Initial training | 2015-01-01 – 2015-04-30 | Initial model fit with observation cutoff **2015-11-01** |
| Validation | 2015-11-01 – 2015-12-31 | Model selection with observation cutoff **2016-07-01** |
| Final refit (planned) | Initial train ∪ validation | Refit on **2016-07-01** before held-out scoring |
| Held-out test | 2016-07-01 – 2016-09-30 | Final evaluation only |
| Outside primary | All other acquisitions | Not used for primary model comparison |
| Administrative observation end | — | **2017-03-31** |

Prespecified coverage sensitivity: if March 2017 completeness is questioned, evaluate the July–August 2016 held-out subset (exclude September) as a sensitivity analysis. Do not choose the primary held-out window based on scores.

**Hard rules**

- No customer overlap among initial train, validation, and held-out.
- Do not use held-out targets for feature selection, protocol changes, or model decisions.
- Held-out labels may be materialized locally for integrity checks but remain reserved for final evaluation.

Chronological partitions are required because acquisition-date splits alone do not guarantee mature labels or as-of feature availability at fit time.

## 3. Landmarks and horizons

| Symbol | Definition |
|---|---|
| $A$ | Acquisition date (first recorded eligible payment) |
| $L$ | Landmark age in days; $L \in \{30, 60\}$ |
| $T$ | Landmark date $T = A + L$ (inclusive calendar arithmetic) |
| H150 | Primary survival horizon: 150 days from $A$ |
| H180 | Monetary horizon: 180 days from $A$ (inclusive) |
| Residual max | At L30: 120 days; at L60: 90 days (so $T +$ residual max $= A + 150$) |

Residual calendar duration from landmark to effective event or censor date may be **zero** when effective churn falls on $T$. Discrete-time models retain day index 0 ([survival modeling](survival_modeling.md)).

## 4. Survival risk set

### 4.1 Inclusive-active eligibility (observable at $T$ only)

A customer enters the landmark survival risk set when all hold:

1. Landmark date within observation.
2. Reliable acquisition anchor.
3. Observable first-acquisition-episode **active** entitlement at $T$.
4. Expiration date **on or after** $T$ (inclusive-active).

Exclude grace-period, confirmed post-acquisition churn, subsequent-episode / reactivated tenure, and unresolved landmark states.

Risk-set membership must not depend on retrospective outcomes or future quality flags.

### 4.2 Eligibility versus outcome usability

Risk-set membership is decided from information available at $T$. Outcome usability under cutoff $C_{\mathrm{obs}}$ is decided separately using the single-grace ascertainment rule ([lifecycle chapter](subscription_lifecycle.md)). Development cohorts under the protocol’s historical cutoffs have complete H150 follow-up for eligible customers; that property need not hold for every future cutoff.

## 5. Monetary target and evaluation population

### 5.1 Definitions

Using recorded eligible payments and inclusive calendar dates:

$$
\begin{aligned}
P^{\mathrm{obs}}_i(T)
&= \sum_{\substack{\text{eligible payments } j \\ A_i \le t_{ij} \le T}} \mathrm{amount}_{ij}, \\[0.5em]
P^{\mathrm{rem}}_i(T)
&= \sum_{\substack{\text{eligible payments } j \\ T < t_{ij} \le A_i + 180}} \mathrm{amount}_{ij}, \\[0.5em]
P^{\mathrm{tot}}_i
&= \sum_{\substack{\text{eligible payments } j \\ A_i \le t_{ij} \le A_i + 180}} \mathrm{amount}_{ij}.
\end{aligned}
$$

**Identity.** For every mature record,

$$
P^{\mathrm{obs}}_i(T) + P^{\mathrm{rem}}_i(T) = P^{\mathrm{tot}}_i.
$$

The economic prediction target at landmark $T$ is $P^{\mathrm{rem}}_i(T)$.

### 5.2 Maturity and incomplete follow-up

A monetary label is mature when $A + 180$ is on or before the relevant observation end (and, for fitting, on or before the fit/selection date). Incomplete follow-up yields a **null** target, never a coerced zero.

### 5.3 Population rules

- Retain churned and reactivated customers in monetary evaluation.
- Full-population L30 vs L60 monetary comparisons require the **same** mature customers.
- Cohort metrics use original cohort membership denominators.

Monetary models themselves are planned; this section fixes the estimand and population rules they must obey.

## 6. Structured monthly-plan comparator eligibility

Observable at $T$ only:

1. Membership in the inclusive-active first-episode survival risk set.
2. Reliably observable current **30-day** plan (null if same-day plan ambiguity).

Do **not** require future plan stability, uninterrupted subscription, or absence of reactivation.

When monetary models are compared (historical baseline, direct regression, structured renewal approximation), they must be scored on the **same** comparator-eligible customers within each landmark. Structured comparison through H180 will require survival/renewal inputs consistent with this protocol; that extension does not change the primary H150 survival evaluation horizon.

## 7. Information availability and leakage prevention

| Class | Rule |
|---|---|
| Predictors | Transactions / lifecycle information with `transaction_date ≤ T` (prefix replay) |
| Monetary labels at fit | $A + 180$ on or before the fit or selection date |
| Survival labels at fit | Confirmed events require confirmation date $\le C_{\mathrm{obs}}$; event-free claims extend only through $\min(A+150,\ C_{\mathrm{obs}}-30)$ in effective-event time |
| Forbidden predictors | Identifiers as features; undated demographics; retrospective full-history quality / ordering-sensitivity flags; future outcomes |
| Administrative metadata | May support diagnostics; must not leak future information into predictors |

Missingness is preserved at the landmark layer. Learned imputers, encoders, and scalers used in modeling are fit on **training customers only** ([survival modeling](survival_modeling.md)).

## 8. Evaluation metrics

### 8.1 Survival metrics

Notation for a fixed landmark $L$. Let $D = 150 - L$ be the maximum residual day on the primary H150 grid ($D = 120$ at L30; $D = 90$ at L60). For customer $i$ in the scored risk set, let $U_i$ be residual time to first effective churn (integer days). Define the survival indicators on the inclusive residual grid $d = 0,\ldots,D$:

$$
Y_i(d) = \mathbf{1}\{U_i > d\}.
$$

Model predictions are survival probabilities $\widehat S_i(d) = \widehat{\mathbb{P}}(U_i > d \mid X_i)$. Cumulative churn risk through day $d$ is $1 - \widehat S_i(d)$; horizon discrimination uses the terminal risk $1 - \widehat S_i(D)$.

For complete H150 development follow-up, ordinary (non-IPCW) scores are used.

| Metric | Definition |
|---|---|
| Daily Brier score | $\displaystyle \mathrm{BS}(d)=\frac{1}{n}\sum_{i=1}^{n}\big(\widehat S_i(d)-Y_i(d)\big)^2$ |
| Mean daily Brier | $\displaystyle \mathrm{MDB}=\frac{1}{D+1}\sum_{d=0}^{D}\mathrm{BS}(d)$ |
| Brier skill vs KM | $1 - \mathrm{MDB}/\mathrm{MDB}_{\mathrm{KM}}$ |
| Horizon ROC AUC | Discrimination for cumulative churn by H150 (risk $=1-\widehat S(D)$) |
| Aggregate calibration gap | Mean predicted survival minus mean observed survival, $\overline{\widehat S}(d) - \overline{Y}(d)$; often reported in percentage points. Positive values indicate overestimation of survival (optimistic retention) |
| Reliability / ECE | Equal-frequency, tie-preserving bins; expected calibration error |
| Risk capture / lift | Event capture among highest-risk fractions; within tied predicted risks that straddle a targeting budget, allocate the remaining budget fractionally (outcomes never break ties) |
| Paired bootstrap | Customer-level nonparametric bootstrap of MeanDailyBrier improvements (1,000 replicates; fixed seed in configuration) |

Model selection among regularized logistic candidates uses **validation MeanDailyBrier**, with ties broken toward stronger regularization (smaller inverse-strength $C$).

Validation was already used for regularization selection; validation metrics are development performance, not held-out generalization.

### 8.2 Monetary metrics (planned)

Candidate monetary metrics include individual MAE/RMSE/signed error, cohort mean/total error, and paired L30/L60 residual-payment comparisons. Final monetary metric freezing accompanies monetary model implementation.

## 9. Evaluation limitations

- Raw metric levels at L30 and L60 are not directly comparable: residual grids, risk sets, and event timing differ.
- Different risk sets imply different conditional estimands; composition changes are not predictive improvements.
- Validation performance is conditional on the development process (including hyperparameter selection).
- Customer-level bootstrap quantifies sampling variability within the validation cohort; it does not establish robustness to future temporal shifts.
- Final out-of-time generalization remains for held-out evaluation after final refit.
- Absolute survival probabilities may be useful for ranking yet poorly calibrated for decision thresholds or naive economic plug-in use ([survival modeling](survival_modeling.md)).
