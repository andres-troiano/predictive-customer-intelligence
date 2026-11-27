# Evaluation Protocol (Frozen at M1.C)

**Status:** Frozen for V1 modeling gates (M3–M5).  
**Depends on:** Population C and payment contract (M1.A); acquisition-anchored lifecycle (M1.B corrected); landmark datasets (M1.C).  
**Does not freeze:** Final model families, hyperparameters, or the exact metric shortlist (deferred to M3/M4).

## 1. Population and prediction unit

| Item | Contract |
|---|---|
| Analysis population | Population C (first recorded eligible payment on/after 2015-01-01) |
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
| Horizon | H180 inclusive: `acquisition_date <= txn <= acquisition_date + 180` |
| At landmark T | Observed = payments with `acq <= txn <= T`; Remaining = payments with `T < txn <= acq+180` |
| Identity | `observed + remaining = total_h180` for every mature record |
| Economic target | Remaining recorded eligible payments at T |
| Maturity | Label mature iff `acq + 180 <= observation_end` (and, for fitting, `<=` the relevant fit/selection date) |
| Incomplete follow-up | Targets are **null**, never coerced to zero |
| Churned customers | Retained in the monetary evaluation population |

Identical mature monetary evaluation customers are required across L30 and L60 for full-population monetary comparisons.

## 4. Survival target and risk set

| Item | Contract |
|---|---|
| Estimand (initial) | Landmark-conditional time to first **effective** churn of the **acquisition episode** |
| Evaluation horizon | H150 from acquisition (residual: 120 days at L30; 90 at L60) |
| Time origin | Landmark date T |
| Effective event | Acquisition-anchored `effective_churn_date` with confirmation `expire + 30` |
| Ascertainment | Conservative bound ≤ `observation_cutoff - 30` (admin: 2017-03-01); fit-time bounds use the fit date − 30 |
| Unconfirmed events | Not labeled as confirmed events |
| Unresolved / incomplete grace | Not treated as known event-free; excluded or conservatively censored with quality flags |

**Initial risk set (observable at T only)**

Require:

1. Landmark within observation.
2. Reliable acquisition anchor.
3. Observable first-acquisition-episode **active** entitlement at T.
4. Expiration **strictly after** T.

Exclude from this risk set: grace, confirmed post-acquisition churn, subsequent episodes / reactivated tenure, unresolved states, and expire-exactly-on-landmark cases (quantified separately).

Risk-set membership must not depend on retrospective outcomes or future quality flags.

Survival and structured-comparator risk sets may differ across landmarks; composition changes are not predictive improvements.

## 5. Structured monthly-plan comparator eligibility

Observable at T only:

1. Membership in the initial first-episode active survival risk set.
2. Reliably observable current 30-day plan (null if same-day plan ambiguity).

Do **not** require future plan stability, uninterrupted subscription, or absence of reactivation.

Historical baseline, direct payment model, and structured renewal model must later be scored on the **same** comparator customers within each landmark.

## 6. Information availability

| Class | Rule |
|---|---|
| Features | Only transactions / lifecycle information with `transaction_date <= T` (prefix replay) |
| Monetary labels at fit | `acq + 180 <=` fit or selection date |
| Survival labels at fit | Confirmed events require `confirmation_date <=` fit-ascertainment cutoff; event-free claims respect the same bound |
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
