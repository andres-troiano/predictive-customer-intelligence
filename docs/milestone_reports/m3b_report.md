# M3.B — Predictive Survival Modeling

**Status:** Complete; ready for M3.C after owner review.  
**Depends on:** M3.A (person-period training, validation grids, train-only KM, predictor allowlist).  
**Config:** `configs/m3b.json`  
**Entry point:** `scripts/run_m3b.py`  
**Aggregates:** `artifacts/m3b/`  
**Customer-level outputs / fitted objects:** `data/interim/m3b/` (local; unpublished)

## 1. Scope and scientific question

M3.B compares two nested discrete-time logistic hazard models against the frozen M3.A Kaplan–Meier (KM) baseline to answer:

How much predictive information about individual churn risk comes from billing-cycle and entitlement structure, and how much additional predictive information comes from observable customer characteristics and behavior?

| Model | Role |
|---|---|
| KM baseline | Train-only population survival curve per landmark (unchanged from M3.A) |
| Logistic Temporal | Flexible residual-time baseline + observable entitlement timing |
| Logistic Full | All Temporal predictors + approved M3.A customer-level predictors |

Both logistic specifications share training data, prediction grids, preprocessing conventions, regularization grid, and evaluation. No additional model families were introduced. Held-out outcomes were not inspected. No final refit was performed.

## 2. Data and temporal contracts

| Input | Use |
|---|---|
| `data/interim/m3a/survival_customers.parquet` | Landmark-eligible customers and frozen predictors |
| `data/interim/m3a/train_person_days_L{30,60}.parquet` | Person-period training rows |
| `data/interim/m3a/val_prediction_grid_L{30,60}.parquet` | Full residual prediction grids |
| `artifacts/m3a/km_daily_L{30,60}.json` | Frozen train-only KM |
| `artifacts/m3a/validation_evaluation.json` | KM metric reconciliation |

| Partition | Acquisition window | Observation cutoff C | Role |
|---|---|---|---|
| initial_train | 2015-01-01 – 2015-04-30 | **2015-11-01** | Fit preprocessing and logistic models |
| validation | 2015-11-01 – 2015-12-31 | **2016-07-01** | Hyperparameter selection and comparison |

| Landmark | Train eligible | Val eligible | Train person-days | Val prediction rows | Residual grid |
|---|---:|---:|---:|---:|---|
| L30 | 50,210 | 62,973 | 4,805,517 | 7,619,733 | days 0–120 |
| L60 | 43,008 | 55,224 | 3,490,669 | 5,025,384 | days 0–90 |

Primary horizon remains H150 from acquisition. Target is first effective churn of the acquisition episode. Day-zero events and inclusive-active eligibility are preserved.

**Outcome availability:** Complete H150 follow-up for all eligible development customers (`share_followup_complete = 1.0`; early censor / unconfirmed = 0). Ordinary (non-IPCW) daily Brier scores are therefore valid under the approved complete-status contract.

KM validation metrics reconcile with M3.A within `atol = 1e-8` (exact match; max abs diff = 0).

## 3. Structural entitlement diagnostic

**Convention:** `remaining_entitlement_days` \(r\) = last observable expire date at landmark \(T\) minus \(T\). Expiration on the landmark calendar day corresponds to \(r = 0\).

### Training diagnostics (initial_train only)

| Landmark | \(n\) | \(r\) known | \(r\) unknown | Events \(d < r\) | \(d = r\) | \(d > r\) | Day-0 rate \(r=0\) | Day-0 rate \(r>0\) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L30 | 50,210 | 50,210 | 0 | 31 | 8,070 | 6,262 | 0.335 | 0.000 |
| L60 | 43,008 | 43,008 | 0 | 41 | 3,785 | 3,376 | 0.129 | 0.000 |

### Lifecycle interpretation and decision

Effective churn equals the acquisition episode’s final `last_expire`. Post-landmark cancellations can set `membership_expire_date` earlier than the expire observed at \(T\), so \(d < r\) is **contractually possible**. Non-cancel updates do not shorten entitlement, but cancels do. Structural impossibility of \(d < r\) is therefore **not** established. Training also shows nonzero \(d < r\) event counts.

**Decision B:** Do **not** impose deterministic zero hazards for \(d < r\). Retain those intervals in the likelihood. Encode \(d\)-vs-\(r\) indicators as ordinary predictors. Apply the same rule to both logistic specifications.

Validation \(d < r\) event counts (transparency only; not a restriction violation under Decision B): L30 = 215 / 17,231 events; L60 = 46 / 9,495 events.

## 4. Predictor and preprocessing specifications

### Raw predictors

**Temporal (both specs):** categorical `residual_day`; scaled `remaining_entitlement_days`; `r_known`; indicators `day_before_entitlement_end` (\(d < r\)), `day_equals_entitlement_end` (\(d = r\)), `day_after_entitlement_end` (\(d > r\)). Unknown \(r\) leaves the three indicators at 0 and marks `r_known = 0` (train had zero unknown \(r\)).

**Full additional (M3.A allowlist):** `observable_plan_days` (categorical), `observable_plan_list_price`, `observable_is_auto_renew`, `observable_plan_ambiguous`, `cum_observed_payment_amount_ntd`, `n_observed_payments`, `n_observed_transactions`, `last_eligible_payment_amount_ntd`, `mean_eligible_payment_amount_ntd`, `days_since_last_payment`, `days_since_last_transaction`, `n_cancel_events_observed`, `n_renewal_like_events_observed`, `had_observable_plan_change`, `registration_to_acquisition_days`.

Excluded: customer IDs, partition/acquisition-month identifiers, outcomes, undated demographics, retrospective quality flags, post-landmark transactions, future renewals.

### Preprocessing (fit on unique initial_train customers per landmark)

- Median imputation + missingness indicators for numeric columns with train missingness.
- Standardization (train mean/scale) for regularized numerics.
- Sparse one-hot for `observable_plan_days`; rare levels collapsed to `OTHER`; unseen validation levels map to `OTHER` / ignored columns.
- Booleans encoded as 0/1 with missingness indicators where needed.
- `residual_day` one-hot with day 0 as reference (dropped) for identifiability with the intercept.
- Shared Temporal columns use identical transforms in Full.

| Spec | L30 encoded columns | L60 encoded columns | Fit \(n\) customers |
|---|---:|---:|---:|
| Temporal | 125 | 95 | 50,210 / 43,008 |
| Full | 167 | 138 | 50,210 / 43,008 |

Train plan-attribute missingness ≈ 0.12–0.25%. No constant columns were excluded. Feature maps: `artifacts/m3b/feature_map_L{landmark}_{spec}.json`.

## 5. Model and optimization details

**Likelihood:** Bernoulli NLL / binary cross-entropy over observed person-period rows. No class weighting, oversampling, subsampling, or per-customer duration weights.

**Model:** \(\operatorname{logit}(h_i(d)) = \alpha_d + \beta' X_i + \gamma' Z_i(d)\).

**Implementation:** `sklearn.linear_model.LogisticRegression` with L2 (`C` inverse regularization), solver `saga`, sparse CSR designs, `max_iter=1000`, `tol=1e-3`, `random_state=20251215`. Warm-start ascending in \(C\). Validation design cached once per specification. Training NLL reported as mean over a fixed ~250k-row subsample for speed (selection uses validation MeanDailyBrier only).

**Survival reconstruction:** \(S_i(-1)=1\); \(S_i(d)=\prod_{j=0}^{d}(1-h_i(j))\) via cumulative `log1p(-h)`. All selected models passed boundedness, monotonicity, and event-mass checks.

**Software:** Python 3.11; scikit-learn 1.9.1; NumPy 2.4.6; pandas 3.1.1; SciPy 1.17.1.

**Compute strategy:** Sparse matrices; batch validation prediction (4,000 customers); retain only best-so-far fitted objects in memory during the grid search; dump selected hazards/survival to `.npy` under `data/interim/m3b/`.

## 6. Hyperparameter search

Prespecified grid: \(C \in \{0.001, 0.01, 0.1, 1.0\}\). Selection: lowest validation MeanDailyBrier among converged fits; ties favor stronger regularization (smaller \(C\)).

### L30 candidates

| Spec | C | Converged | n_iter | MeanDailyBrier | H150 Brier | Train time (s) |
|---|---:|---|---:|---:|---:|---:|
| Temporal | 0.001 | yes | 10 | 0.1438 | 0.1851 | 10.1 |
| Temporal | **0.01** | yes | 12 | **0.1381** | 0.1760 | 11.9 |
| Temporal | 0.1 | yes | 10 | 0.1389 | 0.1750 | 9.9 |
| Temporal | 1.0 | yes | 14 | 0.1397 | 0.1755 | 13.9 |
| Full | **0.001** | yes | 293 | **0.1282** | 0.1594 | 623.4 |
| Full | 0.01 | yes | 47 | 0.1303 | 0.1609 | 99.7 |
| Full | 0.1 | yes | 138 | 0.1323 | 0.1622 | 295.5 |
| Full | 1.0 | yes | 221 | 0.1323 | 0.1615 | 471.8 |

### L60 candidates

| Spec | C | Converged | n_iter | MeanDailyBrier | H150 Brier | Train time (s) |
|---|---:|---|---:|---:|---:|---:|
| Temporal | 0.001 | yes | 32 | 0.1008 | 0.1413 | 23.3 |
| Temporal | 0.01 | yes | 10 | 0.1013 | 0.1417 | 7.4 |
| Temporal | 0.1 | yes | 14 | 0.1002 | 0.1407 | 10.3 |
| Temporal | **1.0** | yes | 39 | **0.1001** | 0.1419 | 28.4 |
| Full | 0.001 | yes | 521 | 0.0948 | 0.1292 | 786.6 |
| Full | 0.01 | yes | 34 | 0.0932 | 0.1257 | 51.3 |
| Full | 0.1 | yes | 57 | 0.0923 | 0.1244 | 86.3 |
| Full | **1.0** | yes | 34 | **0.0921** | 0.1242 | 51.5 |

**Boundary notes for owner review:** L30 Full selected \(C=0.001\) (strongest grid edge). L60 Temporal and Full selected \(C=1.0\) (weakest grid edge). The grid was not expanded based on validation performance.

## 7. Primary validation results

MeanDailyBrier = uniform mean of ordinary daily Brier scores over residual days \(0,\ldots,D\) (\(D=120\) for L30; \(D=90\) for L60).

BrierSkill = \(1 - \mathrm{MeanDailyBrier}_\text{model} / \mathrm{MeanDailyBrier}_\text{KM}\).

### L30

| Model | Selected C | MeanDailyBrier | Abs. Δ vs KM | Brier skill vs KM | H150 Brier | H150 ROC AUC | H150 gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KM | — | 0.1559 | 0 | 0 | 0.1989 | 0.50† | −1.24 |
| Logistic Temporal | 0.01 | 0.1381 | +0.0178 | 0.114 | 0.1760 | 0.755 | −6.13 |
| Logistic Full | 0.001 | 0.1282 | +0.0276 | 0.177 | 0.1594 | 0.775 | −5.31 |

† KM ties → non-informative discrimination reported as 0.5.

Incremental: Temporal vs KM skill **11.4%**; Full vs Temporal skill **7.1%** (MeanDailyBrier drop 0.0099).

### L60

| Model | Selected C | MeanDailyBrier | Abs. Δ vs KM | Brier skill vs KM | H150 Brier | H150 ROC AUC | H150 gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KM | — | 0.1022 | 0 | 0 | 0.1424 | 0.50† | +0.45 |
| Logistic Temporal | 1.0 | 0.1001 | +0.0021 | 0.020 | 0.1419 | 0.666 | −6.31 |
| Logistic Full | 1.0 | 0.0921 | +0.0102 | 0.099 | 0.1242 | 0.771 | −1.36 |

Incremental: Temporal vs KM skill **2.0%** (modest); Full vs Temporal skill **8.1%** (MeanDailyBrier drop 0.0081).

L30 vs L60 metric levels are not directly comparable (different risk sets, prevalences, and residual horizons).

## 8. Selected-horizon results

Checkpoints match M3.A. Populations identical across models within landmark. Gap = mean predicted survival − observed survival (pp). ROC AUC uses cumulative churn risk \(1-S_i(d)\) vs \(1-Y_i(d)\).

### L30 (n = 62,973)

| Residual day | Acq. age | Model | Mean Ŝ | Obs. S | Gap (pp) | Brier | ROC AUC |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 30 | KM | 0.902 | 0.931 | −2.96 | 0.0649 | 0.50 |
| 0 | 30 | Temporal | 0.942 | 0.931 | +1.04 | 0.0455 | 0.930 |
| 0 | 30 | Full | 0.941 | 0.931 | +0.98 | 0.0459 | 0.943 |
| 60 | 90 | KM | 0.786 | 0.797 | −1.12 | 0.1618 | 0.50 |
| 60 | 90 | Temporal | 0.740 | 0.797 | −5.70 | 0.1446 | 0.788 |
| 60 | 90 | Full | 0.758 | 0.797 | −3.89 | 0.1366 | 0.781 |
| 90 | 120 | KM | 0.744 | 0.752 | −0.79 | 0.1867 | 0.50 |
| 90 | 120 | Temporal | 0.699 | 0.752 | −5.29 | 0.1671 | 0.754 |
| 90 | 120 | Full | 0.712 | 0.752 | −3.97 | 0.1528 | 0.775 |
| 120 | 150 | KM | 0.714 | 0.726 | −1.24 | 0.1989 | 0.50 |
| 120 | 150 | Temporal | 0.665 | 0.726 | −6.13 | 0.1760 | 0.755 |
| 120 | 150 | Full | 0.673 | 0.726 | −5.31 | 0.1594 | 0.775 |

### L60 (n = 55,224)

| Residual day | Acq. age | Model | Mean Ŝ | Obs. S | Gap (pp) | Brier | ROC AUC |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 60 | KM | 0.984 | 0.984 | +0.08 | 0.0161 | 0.50 |
| 0 | 60 | Temporal | 0.991 | 0.984 | +0.76 | 0.0127 | 0.979 |
| 0 | 60 | Full | 0.990 | 0.984 | +0.63 | 0.0133 | 0.981 |
| 30 | 90 | KM | 0.916 | 0.908 | +0.79 | 0.0833 | 0.50 |
| 30 | 90 | Temporal | 0.880 | 0.908 | −2.85 | 0.0817 | 0.697 |
| 30 | 90 | Full | 0.910 | 0.908 | +0.15 | 0.0783 | 0.802 |
| 60 | 120 | KM | 0.867 | 0.857 | +1.00 | 0.1225 | 0.50 |
| 60 | 120 | Temporal | 0.811 | 0.857 | −4.62 | 0.1199 | 0.680 |
| 60 | 120 | Full | 0.850 | 0.857 | −0.71 | 0.1102 | 0.779 |
| 90 | 150 | KM | 0.833 | 0.828 | +0.45 | 0.1424 | 0.50 |
| 90 | 150 | Temporal | 0.765 | 0.828 | −6.31 | 0.1419 | 0.666 |
| 90 | 150 | Full | 0.814 | 0.828 | −1.36 | 0.1242 | 0.771 |

## 9. Diagnostics and interpretation

### Prediction heterogeneity (H150 survival)

| Landmark | Spec | Mean | SD | p10 | p50 | p90 | Distinct (6 dp) |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 | Temporal | 0.665 | 0.154 | 0.499 | 0.690 | 0.808 | 176 |
| L30 | Full | 0.673 | 0.240 | 0.356 | 0.712 | 0.882 | 6,806 |
| L60 | Temporal | 0.765 | 0.107 | 0.681 | 0.718 | 1.000 | 184 |
| L60 | Full | 0.814 | 0.176 | 0.565 | 0.880 | 0.993 | 9,577 |

Temporal predictions cluster by entitlement structure; Full spreads individual forecasts substantially.

### Temporal patterns and coefficients (regularized; associative only)

Across selected fits, `day_equals_entitlement_end` has large positive hazard association; `day_before_entitlement_end` / `day_after_entitlement_end` and larger `remaining_entitlement_days` associate with lower hazard. Full adds associations such as higher hazard with `n_cancel_events_observed` and `days_since_last_payment`, and lower hazard with `observable_is_auto_renew` (L30) or renewal-like activity (L60). These are not causal effects.

### Numerical stability

All selected candidates converged. Survival properties OK. Synthetic unit tests cover hazard→survival reconstruction, Brier aggregation, and selection tie-breaks. One synthetic fit test emitted `ConvergenceWarning` under a tiny `max_iter` setting (test-only; production max_iter=1000).

### Hypothesis support

Results support the research question directionally: entitlement/residual-time structure improves on KM (strongly at L30; modestly at L60), and customer-level observables add further MeanDailyBrier skill at both landmarks. Longer-horizon logistic predictions show negative calibration gaps (under-predicting survival / over-predicting cumulative churn), especially Temporal at L60 H150 (−6.3 pp). Detailed calibration, subgroups, and uncertainty are deferred to M3.C.

Validation was used for \(C\) selection; generalization claims require untouched held-out evaluation (out of scope here).

## 10. Resources and reproduction

```bash
uv sync --extra dev
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m3a.py   # prerequisite
uv run python scripts/run_m3b.py
uv run pytest -q
```

### Files changed / added

| Path | Role |
|---|---|
| `configs/m3b.json` | Paths, grids, regularization, structural Decision B |
| `src/customer_intelligence/m3b/` | Entitlement diagnostic, preprocess, design, models, survival, evaluate, figures, pipeline |
| `scripts/run_m3b.py` | Entry point |
| `tests/test_m3b_survival_models.py` | Focused contract and analytic tests |
| `docs/milestone_reports/m3b_report.md` | This report |
| `README.md` | Status / reproduction |
| `pyproject.toml` / `uv.lock` | Dependency lock updates for M3.B stack |

Owner specs and historical milestone reports were not modified.

### Runtime and memory

- Wall time for full development run: **~2,595 s** (~43 min).
- Peak memory was not instrumented; design uses sparse CSR + batched validation scoring. Reasonable estimate: **~8–16 GB** peak while caching the L30 Full validation design (~7.6M sparse rows) alongside a saga fit.

### Artifacts

| Location | Contents |
|---|---|
| `artifacts/m3b/` | Run summary, primary/candidate tables, entitlement diagnostic, feature maps, figures |
| `artifacts/m3b/figures/` | Mean survival curves, daily Brier curves, H150 prediction distributions (L30/L60) |
| `data/interim/m3b/` | Selected `model_*.joblib`, `val_survival_*.npy`, `val_hazards_*.npy`, prediction summary parquets |

Customer-level predictions and fitted objects remain local and unpublished.

### Tests

`uv run pytest -q` → **113 passed**, 2 ConvergenceWarning notes in a synthetic independence test (6.17 s).

### Warnings / unresolved issues for review

1. Selected \(C\) at grid boundaries for L30 Full (\(C=0.001\)) and L60 Temporal/Full (\(C=1.0\)).
2. Longer-horizon logistic calibration gaps (negative) vs KM; M3.C should examine calibration without changing the M3.B selection rule retrospectively.
3. Training NLL in candidate tables is a subsample mean (documented); selection metric is validation MeanDailyBrier only.

## 11. Readiness for M3.C

Selected Temporal and Full models, validation survival/hazard arrays, feature maps, and aggregate metrics are suitable for deeper evaluation and interpretation in M3.C.

No material blocker was found that requires re-running M3.B before proceeding, subject to owner review of:

- Decision B (no hard zero-hazard for \(d < r\));
- Boundary-selected regularization values;
- Negative mid/long-horizon calibration gaps for logistic specs.

Do not proceed to M3.C or M4 until the owner approves this milestone.
