# Evaluation Protocol (Frozen at M1 closure)

**Status:** Frozen for V1 modeling gates (M3–M5), with M1-closure survival-boundary amendments.  
**Depends on:** Population C and payment contract (M1.A); acquisition-anchored lifecycle (M1.B corrected); landmark datasets (M1.C + closure corrections).  
**Does not freeze:** Final model families, hyperparameters, or the exact metric shortlist (deferred to M3/M4).

## 1. Population and prediction unit

| Item | Contract |
|---|---|
| Analysis population | **Population C:** matched membership with registration date within observed coverage (2015-01-01–2017-03-31); first observed eligible payment on or after registration; N = 661,238. Reduces historical-entry ambiguity but does **not** prove true paid acquisition or represent all KKBox customers |
| Prediction unit | Customer at landmark L ∈ {30, 60} days after acquisition |
| Date convention | Inclusive calendar dates; end-of-day state after same-day ordered events |
| Membership | Retain Population C members regardless of lifecycle state at the landmark |

## 2. Temporal partitions (acquisition cohorts)

| Stage | Acquisition window (inclusive) | Fitting / use |
|---|---|---|
| Initial train | 2015-01-01 – 2015-04-30 | Initial fit on 2015-11-01 |
| Validation | 2015-11-01 – 2015-12-31 | Selection on 2016-07-01 |
| Final refit | Initial train ∪ validation | Refit on 2016-07-01 |
| Held-out test | 2016-07-01 – 2016-09-30 | Final evaluation only |
| Outside primary | All other acquisitions | Not used for primary model comparison |
| Admin observation end | 2017-03-31 | Feature/label observation cutoff |

Prespecified coverage sensitivity: July–August 2016 held-out acquisitions (exclude September) if March completeness is questioned.

**Hard rules**

- No customer overlap among initial train, validation, and held-out.
- Do not use held-out target distributions for feature selection, protocol changes, or model decisions.
- Held-out labels may be materialized locally for integrity checks but remain reserved for final evaluation.

## 3. Monetary target

| Item | Contract |
|---|---|
| Payment definition | Recorded eligible payments (M1.A); amounts in NTD |
| Horizon | **H180** inclusive: `acquisition_date <= txn <= acquisition_date + 180` |
| At landmark T | Observed = payments with `acq <= txn <= T`; Remaining = payments with `T < txn <= acq+180` |
| Identity | `observed + remaining = total_h180` for every mature record |
| Economic target | Remaining recorded eligible payments at T |
| Maturity | Label mature iff `acq + 180 <= observation_end` (and, for fitting, `<=` the relevant fit/selection date) |
| Incomplete follow-up | Targets are **null**, never coerced to zero |
| Churned customers | Retained in the monetary evaluation population |

Identical mature monetary evaluation customers are required across L30 and L60 for full-population monetary comparisons.

## 4. Survival target and risk set

### 4.1 Conditional estimand

Landmark-conditional time to first **effective** churn of the **acquisition episode**, among customers observably **inclusive-active** in that episode at landmark T (reliable acquisition anchor). This is a conditional-on-risk-set estimand, not a marginal Population C survival curve.

Primary evaluation horizon: **H150** from acquisition (residual calendar follow-up: up to 120 days at L30; 90 at L60). Monetary horizon remains **H180**.

The structured monetary comparator will later require a defensible survival/renewal prediction through **H180** for its monthly-plan subset; that extension is specified in M3/M4 and does not change the primary H150 survival evaluation horizon here.

### 4.2 Ascertainment (grace applied once)

| Symbol | Meaning |
|---|---|
| `C` | `observation_cutoff` — last date through which outcomes may be observed (admin end, or a historical fit/selection date when simulating as-of knowledge) |
| `C − 30` | `effective_event_cutoff` — latest **effective** event date confirmable by C |

A confirmed effective churn on date E (confirmation = E + 30 under the approved grace contract) is ascertainable when:

- `confirmation_date <= C`, equivalently
- `E <= C − 30`.

Do **not** require `confirmation_date <= C − 30`. That would apply the grace delay twice.

The same rule applies at initial fit, validation/selection, final refit, and held-out evaluation, substituting the relevant observation cutoff for C.

Unconfirmed effective churns are not labeled as confirmed events. Unresolved or incomplete-grace outcome histories are not treated as known event-free; they are excluded or conservatively censored with quality flags. Conservative effective-date censoring is preserved when confirmation is unavailable.

### 4.3 Initial risk set (observable at T only)

Require:

1. Landmark within observation.
2. Reliable acquisition anchor.
3. Observable first-acquisition-episode **active** entitlement at T.
4. Expiration **on or after** T (inclusive-active).

Exclude: grace-period, confirmed post-acquisition churn, subsequent-episode / reactivated tenure, and unresolved landmark states.

Risk-set membership must not depend on retrospective outcomes or future quality flags.

### 4.4 Calendar duration vs model time encoding

`observed_residual_duration_days` is the **calendar** gap `(effective_event_or_censor_date − landmark_date).days` and may be **zero** when effective churn falls exactly on the landmark. The underlying effective churn date is not altered.

M3 must use a consistent **model-specific** time encoding that accommodates boundary events (for example an inclusive integer-day index or an initial discrete hazard interval), applied uniformly to events, censoring, and evaluation horizons. Do not drop zero-calendar-duration risk-set members or invent timestamps.

Survival and structured-comparator risk sets may differ across landmarks; composition changes are not predictive improvements.

## 5. Structured monthly-plan comparator eligibility

Observable at T only:

1. Membership in the inclusive-active first-episode survival risk set.
2. Reliably observable current 30-day plan (null if same-day plan ambiguity).

Do **not** require future plan stability, uninterrupted subscription, or absence of reactivation.

Historical baseline, direct payment model, and structured renewal model must later be scored on the **same** comparator customers within each landmark. Structured CLV through H180 depends on M3/M4 survival/renewal predictions as noted above.

## 6. Information availability

| Class | Rule |
|---|---|
| Features | Only transactions / lifecycle information with `transaction_date <= T` (prefix replay) |
| Monetary labels at fit | `acq + 180 <=` fit or selection date |
| Survival labels at fit | Confirmed events require `confirmation_date <=` the fit/selection observation cutoff C; event-free claims may extend only through `min(H150_end, C − 30)` in effective-event time |
| Forbidden predictors | Identifiers; undated demographics; retrospective full-history quality / ordering-sensitivity flags; future outcomes |

Missingness is preserved. No imputers, encoders, scalers, or other learned preprocessing fitted on the full dataset in M1.

## 7. Evaluation population consistency

| Comparison | Requirement |
|---|---|
| L30 vs L60 monetary (full population) | Same mature customers |
| Baseline vs direct vs structured (monetary) | Same structured-comparator eligible customers at that landmark |
| Cohort metrics | Original cohort membership; do not drop churned members from monetary cohort totals |
| Reporting | State denominators, eligibility filters, and landmark explicitly |

## 8. Metrics (candidates; finalize in M3/M4)

| Level | Candidates |
|---|---|
| Survival | Temporal calibration; censoring-aware time-dependent Brier; concordance |
| Individual payments | MAE, RMSE, signed mean error; optional rank/lift |
| Cohort value | Error in mean/total payments; signed bias; relative error when defined |
| Early prediction | Paired L30/L60 residual payment error and cohort bias |

## 9. Analytical entities

| Entity | Grain | Role |
|---|---|---|
| `fct_customer_landmarks` | `(msno, landmark_days)` | Foundation: eligibility, features, labels |
| `mart_clv_landmarks` | `(msno, landmark_days)` | Features + monetary labels |
| `mart_survival_landmarks` | `(msno, landmark_days)` | Features + survival fields |
| `meta.temporal_partitions` / `meta.acquisition_cohorts` | Aggregate | Split and cohort scaffolding |

Customer-level outputs remain local and unpublished.

## 10. Out of scope until later milestones

Model training; final hazard encodings / IPCW estimators; hyperparameter search; Bayesian or multi-state models; changing Population C or the payment contract.
