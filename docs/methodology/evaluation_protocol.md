# Temporal Evaluation Protocol

At fixed ages after acquisition, the project asks two related questions: how likely is first-episode churn over the remaining days through day 150, and what sum of remaining eligible payments is recorded through day 180. This chapter states the experimental rules that make those questions well-defined: temporal partitions, landmarks and horizons, survival and monetary estimands, information availability, the held-out prediction freeze, and statistical comparisons. Population and payment definitions appear in [Data Sources and Analytical Population](data_and_population.md); lifecycle and churn definitions appear in [Subscription Lifecycle Reconstruction](subscription_lifecycle.md); survival mathematics appear in [Discrete-Time Survival Modeling](survival_modeling.md); monetary architectures appear in [Customer Value Modeling](customer_value_modeling.md).

**Development evaluation** (initial training and validation under historical cutoffs) supports model selection and scientific exploration. **Final held-out evaluation** uses a later acquisition window after a pooled refit and an outcome-blind prediction freeze. Held-out metrics are reported in [survival results](../research/survival_results.md) and [customer value results](../research/customer_value_results.md).

## 1. Prediction objectives

### 1.1 Survival

At landmark age \(L \in \{30, 60\}\) days after acquisition date \(A\), among customers in the inclusive-active first-acquisition-episode risk set, predict the distribution of residual time to first **effective** churn of the acquisition episode. Primary evaluation uses horizon **H150** measured from acquisition. This is a **conditional-on-risk-set** estimand, not a marginal survival curve over the full analytical population.

### 1.2 Remaining payments

At the same landmarks, for administratively mature customers, predict **remaining recorded eligible payments** through **H180** from acquisition. Churned and reactivated customers remain in the monetary evaluation population. Survival and monetary objectives share landmarks and information rules but use different eligibility filters and targets.

### 1.3 Prediction unit

The prediction unit is a customer at a specified landmark: key \((\texttt{msno}, L)\). Date convention: inclusive calendar dates; end-of-day state after same-day ordered events ([lifecycle chapter](subscription_lifecycle.md)).

## 2. Temporal partitions

Acquisitions are partitioned by acquisition date. Partition membership does not overlap across initial train, validation, and held-out.

| Stage | Acquisition window (inclusive) | Use |
|---|---|---|
| Initial training | 2015-01-01 – 2015-04-30 | Initial model fit with observation cutoff **2015-11-01** |
| Validation | 2015-11-01 – 2015-12-31 | Model selection with observation cutoff **2016-07-01** |
| Final refit | Initial train ∪ validation | Pooled refit with cutoff **2016-07-01** before held-out scoring |
| Held-out test | 2016-07-01 – 2016-09-30 | Final evaluation only |
| Outside primary | All other acquisitions | Not used for primary model comparison |
| Administrative observation end | — | **2017-03-31** |

**Hard rules**

- No customer overlap among initial train, validation, and held-out.
- Do not use held-out targets for feature selection, protocol changes, or model decisions.
- Chronological partitions are required because acquisition-date splits alone do not guarantee mature labels or as-of feature availability at fit time.

## 3. Landmarks and horizons

| Symbol | Definition |
|---|---|
| \(A\) | Acquisition date (first recorded eligible payment) |
| \(L\) | Landmark age in days; \(L \in \{30, 60\}\) |
| \(T\) | Landmark date \(T = A + L\) (inclusive calendar arithmetic) |
| H150 | Primary survival horizon: 150 days from \(A\) |
| H180 | Monetary horizon: 180 days from \(A\) |
| Residual max | At L30: 120 days; at L60: 90 days (so \(T +\) residual max \(= A + 150\)) |

Residual calendar duration from landmark to effective event or censor date may be **zero** when effective churn falls on \(T\). Discrete-time models retain day index 0 ([survival modeling](survival_modeling.md)).

## 4. Survival risk set

### 4.1 Inclusive-active eligibility (observable at \(T\) only)

A customer enters the landmark survival risk set when all hold:

1. Landmark date within observation.
2. Reliable acquisition anchor.
3. Observable first-acquisition-episode **active** entitlement at \(T\).
4. Expiration date **on or after** \(T\) (inclusive-active).

Exclude grace-period, confirmed post-acquisition churn, subsequent-episode / reactivated tenure, and unresolved landmark states. Risk-set membership must not depend on retrospective outcomes or future quality flags.

### 4.2 Eligibility versus outcome usability

Risk-set membership is decided from information available at \(T\). Outcome usability under the observation cutoff is decided separately using the single-grace ascertainment rule ([lifecycle chapter](subscription_lifecycle.md)): effective events require confirmation within a **30-day grace** period; incomplete ascertainment is handled by the protocol’s censored/unusable labels rather than by silent zero imputation.

## 5. Monetary target and evaluation population

### 5.1 Target

Remaining recorded eligible payments from strictly after \(T\) through \(A+180\):

\[
Y_L = P(A+180) - P(T).
\]

Total restricted-horizon value is \(P(T) + Y_L\). Incomplete follow-up before \(A+180\) yields a **null** label, never a coerced zero.

### 5.2 Populations

| Symbol | Definition |
|---|---|
| **F** | Mature monetary population at the landmark (administrative maturity: \(A+180\) on or before observation end; landmark within observation) |
| **R** | \(F\) ∩ survival risk set |
| **S** | \(R\) ∩ structured comparator (unambiguous observable plan days \(= 30\) at \(T\)) |

Nesting: \(S \subseteq R \subseteq F\). The same customer IDs appear in \(F\) at L30 and L60. Comparisons across different populations are not direct superiority tests.

### 5.3 Scoring convention

Continuous regressors may produce negative raw forecasts. **Scored** predictions apply a nonnegative projection \(\max(\hat y, 0)\) before RMSE and related metrics. Raw predictions are retained for diagnostics where applicable.

## 6. Information availability

At landmark \(T\), predictors may use only information knowable from transactions and membership records dated on or before \(T\), under the project’s same-day ordering and point-in-time reconstruction rules. Future payments, future plan or price changes, and realized survival outcomes after \(T\) are forbidden as features. Survival-conditioned monetary models may use **frozen** survival probabilities as weights; they must not condition on realized future scenario membership at inference.

## 7. Development selection and final refit

On development data, architectures and hyperparameters were selected under the validation cutoffs (for survival: minimum Mean Daily Brier; for ridge: frozen \(\lambda\) with refit \(\alpha = n_{\mathrm{refit}}\cdot\lambda\); for other grids: minimum projected validation RMSE within predeclared candidates). After selection, components were **refit** on the pooled final-refit population with frozen hyperparameters, then applied to held-out customers.

## 8. Held-out prediction freeze and evaluation sequence

1. Rebuild train-dependent preprocessing on the final-refit population.
2. Refit survival and monetary families with frozen parameters.
3. Generate held-out predictions from landmark information only.
4. Persist predictions and write a freeze manifest with content hashes; a freeze lock forbids overwriting those files.
5. Record a machine-readable **evaluation specification** (primary contrasts, seeds, intervals, eligibility rules) and complete outcome-blind preflight checks (manifest digest, population counts, inventory, deterministic replay samples).
6. Only after preflight success, load held-out outcomes, join by \((\texttt{msno}, L)\), and compute metrics.

The evaluation specification was frozen before outcome access. Engineering smoke runs with a reduced bootstrap replicate count accessed outcomes after that freeze and before the reported **10,000-replicate** evaluation; reported scientific numbers come from the full evaluation run. Two evaluation-code crash fixes (stale column lists; null-safe labels in a descriptive table) occurred after first outcome access without changing estimands, populations, seeds, or replicate counts.

Integrity checks re-verify the prediction freeze digest after evaluation. Authoritative frozen predictions must not be regenerated or replaced for convenience.

## 9. Metrics

### 9.1 Survival

Mean Daily Brier over the residual grid including day 0; terminal and boundary Brier scores; discrimination (ROC AUC for cumulative churn); calibration-in-the-large; reliability / ECE where applicable; risk capture at targeting fractions.

### 9.2 Monetary

On scored predictions: RMSE, MSE, MAE, signed mean error (prediction − actual), MSE skill versus the frozen historical mean for the same population, aggregate signed and relative errors. Value capture and grouped calibration are descriptive.

## 10. Statistical comparisons and evidence hierarchy

### 10.1 Resampling

Uncertainty for primary monetary contrasts uses **paired customer bootstrap** (10,000 replicates). Within a landmark, the same resampled customer indices are applied to both models. For the cross-landmark contrast, customers are aligned by ID and resampled jointly across landmarks. Seeds are portable deterministic integers (not Python `hash()`). Percentile intervals; standard errors are the sample standard deviation of replicate statistics (\(\mathrm{ddof}=1\)).

Customer bootstrap uncertainty describes sampling variability among customers in the evaluation cohort. It does **not** quantify uncertainty across future temporal regimes, cohort composition shifts, or alternative model refits.

### 10.2 Primary monetary family (nine contrasts)

Estimand: \(\Delta\mathrm{RMSE} = \mathrm{RMSE}_A - \mathrm{RMSE}_B\) on remaining H180 payments (scored); **negative favors \(A\)**.

1. Direct boosting vs historical mean on **F** (L30, L60)
2. Two-part vs direct boosting on **F** (L30, L60)
3. Survival-conditioned binary-scenario (Full) vs specialized direct on **R** (L30, L60)
4. Multi-interval vs binary-scenario survival-conditioned (Full) on **R** (L30, L60)
5. Direct boosting at L60 vs L30 on identical **F** customers

Family-wise \(\alpha = 0.05\); Bonferroni \(k=9\); adjusted percentile quantiles \(0.05/18\) and \(1-0.05/18\). Report nominal and adjusted intervals separately.

### 10.3 Evidence hierarchy

| Layer | Role |
|---|---|
| Nine primary monetary contrasts with Bonferroni intervals | Confirmatory for held-out monetary comparison |
| Companion waiting statistics (relative MSE reduction, skill change) with nominal intervals | Confirmatory companions to the cross-landmark contrast |
| Secondary monetary and survival contrasts with nominal intervals | Supporting; not promoted by held-out peeking |
| Prespecified descriptive diagnostics (calibration, value capture, cohorts, error concentration, corrected commercial-transition windows) | Descriptive / retrospective as labeled |
| Post-hoc exploratory decompositions (e.g. entitlement-band gap shares, segment SSE loci) | Exploratory; never confirmatory |

Do not describe every held-out metric or diagnostic decomposition as confirmatory.

## 11. Related reading

- [Customer Value Modeling](customer_value_modeling.md)
- [Early Customer Value Prediction](../research/customer_value_results.md)
- [Predicting Subscription Churn with Discrete-Time Survival Models](../research/survival_results.md)
- [Reproducing the Analysis](../reproducibility.md)
