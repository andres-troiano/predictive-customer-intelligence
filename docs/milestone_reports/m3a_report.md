# M3.A — Survival Modeling Foundation and Kaplan–Meier Baseline

**Status:** Complete; ready for M3.B after owner review.  
**Depends on:** M1 closure (inclusive-active risk sets; single-grace ascertainment); M2 KM estimator.  
**Config:** `configs/m3a.json`  
**Entry point:** `scripts/run_m3a.py`  
**Aggregates:** `artifacts/m3a/`  
**Customer-level outputs:** `data/interim/m3a/` (local; unpublished)

## 1. Reproduction

```bash
uv sync --extra dev
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite (closure-corrected landmarks)
uv run python scripts/run_m3a.py
uv run pytest -q
```

## 2. Files changed

| Path | Role |
|---|---|
| `configs/m3a.json` | Cutoffs, residual grids, predictor allowlist, reconciliation checks |
| `src/customer_intelligence/m3a/` | Outcomes, datasets, daily KM, evaluation, pipeline |
| `scripts/run_m3a.py` | Runnable entry point |
| `tests/test_m3a_survival.py` | Contract tests (day-0/H150, confirmation bounds, grids, KM, isolation) |
| `docs/milestone_reports/m3a_report.md` | This report |
| `README.md` | Status / reproduction pointer |

Owner specs and historical milestone reports were not modified.

## 3. Data sources and observation cutoffs

| Input | Use |
|---|---|
| M1.C landmarks | Inclusive-active eligibility; candidate predictors at T |
| M1.B lifecycle | Acquisition-episode effective / confirmation dates |
| M2 `kaplan_meier` | Cross-check for daily KM alignment |

| Partition | Acquisition window | Observation cutoff C | Role |
|---|---|---|---|
| initial_train | 2015-01-01 – 2015-04-30 | **2015-11-01** | Fit KM; build training person-days |
| validation | 2015-11-01 – 2015-12-31 | **2016-07-01** | Score frozen train KM |

Held-out and outside-primary partitions are excluded. Partition filters are applied before outcome analysis. Labels are reconstructed as-of each historical C (grace once: `confirmation_date ≤ C`); administrative-end outcomes are not blindly reused.

## 4. Predictor allowlist

Compact M1.C mapping (missingness preserved; no learned transforms):

`remaining_entitlement_days`, `observable_plan_days`, `observable_plan_list_price`, `observable_is_auto_renew`, `observable_plan_ambiguous`, `cum_observed_payment_amount_ntd`, `n_observed_payments`, `n_observed_transactions`, `last_eligible_payment_amount_ntd`, `mean_eligible_payment_amount_ntd`, `days_since_last_payment`, `days_since_last_transaction`, `n_cancel_events_observed`, `n_renewal_like_events_observed`, `had_observable_plan_change`, `registration_to_acquisition_days`.

Temporal features exposed for M3.B: `residual_day` and `d < r` / `d = r` / `d > r` indicators (`r = remaining_entitlement_days`; expire-on-T → `r = 0`; unknown `r` preserved as null indicators).

Excluded: IDs, undated demographics, partition/outcome fields, future transactions, retrospective quality flags, structured-comparator filter (all eligible plans retained).

Plan-attribute missingness among eligible rows is low (~0.2–0.5% for plan days/price/auto-renew). Details: `artifacts/m3a/predictor_allowlist.json`.

## 5. Cohort and event counts

Reconciliation vs M1 closure / M2 independent checks (**exact match**):

| Landmark | Train eligible | Val eligible | Combined events through H150 | Combined day-0 events |
|---|---:|---:|---:|---:|
| L30 | 50,210 | 62,973 | 31,594 | 9,260 |
| L60 | 43,008 | 55,224 | 16,697 | 1,573 |

## 6. Outcome availability and censoring

At the approved historical cutoffs, **full H150 follow-up is complete** for all eligible development customers (share complete = 1.0). Unusable / early-censor / unconfirmed counts are **0**.

| Landmark | Partition | Confirmed events | Event-free through H150 |
|---|---|---:|---:|
| L30 | train | 14,363 | 35,847 |
| L30 | validation | 17,231 | 45,742 |
| L60 | train | 7,202 | 35,806 |
| L60 | validation | 9,495 | 45,729 |

Eligibility (observable inclusive-active risk set) is kept separate from outcome usability. No negative labels are assigned to unknown intervals.

## 7. Training and prediction row counts

| Landmark | Train customers | Train person-day rows | Val customers | Pred grid rows | Rows / customer |
|---|---:|---:|---:|---:|---:|
| L30 | 50,210 | 4,805,517 | 62,973 | 7,619,733 | 121 |
| L60 | 43,008 | 3,490,669 | 55,224 | 5,025,384 | 91 |

Training path: event on day `k` → zeros through `k−1`, one on `k`, stop; event-free → zeros through residual max (120 / 90). Prediction path: full residual grid independent of outcomes (input works with outcome columns removed). Compact customer table stored separately; person-day expansions written in batches.

Local paths: `data/interim/m3a/survival_customers.parquet`, `train_person_day_L{30,60}.parquet`, `val_prediction_grid_L{30,60}.parquet`.

## 8. Baseline results (train-only daily KM → validation)

Daily KM with `S(−1)=1`, day-0 events in the first step, events before end-of-day censoring, `S(d)=P(T>d)`. Fit on initial_train only. Cross-checks: exact alignment with M2 step KM; hazards equal training-row daily event fractions; terminal survival equals event-free fraction under complete follow-up.

### L30 validation (N = 62,973; complete follow-up)

| Residual day | Acq age | Predicted Ŝ | Observed Ŝ | Gap (pp) | Brier |
|---:|---:|---:|---:|---:|---:|
| 0 | 30 | 0.902 | 0.931 | −2.96 | 0.065 |
| 60 | 90 | 0.786 | 0.797 | −1.12 | 0.162 |
| 90 | 120 | 0.744 | 0.752 | −0.79 | 0.187 |
| 120 | 150 | 0.714 | 0.726 | −1.24 | 0.199 |

### L60 validation (N = 55,224; complete follow-up)

| Residual day | Acq age | Predicted Ŝ | Observed Ŝ | Gap (pp) | Brier |
|---:|---:|---:|---:|---:|---:|
| 0 | 60 | 0.984 | 0.984 | +0.08 | 0.016 |
| 30 | 90 | 0.916 | 0.908 | +0.79 | 0.083 |
| 60 | 120 | 0.867 | 0.857 | +1.00 | 0.123 |
| 90 | 150 | 0.833 | 0.828 | +0.45 | 0.142 |

Ordinary Brier applies (no early censoring). Figures: `artifacts/m3a/figures/km_train_vs_validation_L{30,60}.png`. Curves: `artifacts/m3a/km_daily_L{30,60}.json`.

## 9. Resource use

- Wall time ≈ **41 s** for the full M3.A run on local hardware.
- Customer table ≈ 8.7 MB; train person-day parquets ≈ 5.7 MB; validation grids ≈ 9.1 MB (compressed).

## 10. Tests

**99 passed** full suite, including **19** M3.A cases covering:

- Day-0 and H150 boundary events; event after H150
- Confirmation exactly at C and after C
- Early censoring; unresolved outcomes; complete follow-up
- Unique keys; contiguous training days; at most one positive; correct stopping
- Prediction grids of 121 / 91 rows; invariance to future outcomes
- KM invariance to validation outcomes; monotonicity; hazard reconciliation
- Partition isolation / cutoff config

## 11. Assumptions and limitations

- Residual time is an inclusive integer day index with valid duration 0.
- Development cohorts have complete H150+grace by their historical C; this will not hold for all future cutoffs or populations.
- KM is a population-level reference (one curve per landmark), not an individual model.
- No IPCW in this stage; ordinary Brier requires known status (satisfied here).
- Predictor encoding and model selection are deferred to M3.B.
- Customer-level tables remain local and unpublished.

## 12. Readiness for M3.B

**Ready.** M3.A leaves:

1. Compact customer-level survival table with as-of-C labels and allowlisted predictors  
2. Batched training person-day builder and validation prediction grids  
3. Frozen train-only daily KM benchmark with validated reconciliation and validation metrics  

M3.B may fit discrete-time logistic (or related) models on the training rows and score the prediction grids without reopening eligibility or ascertainment contracts.

**Stop after M3.A** — no logistic regression, Cox, H180 survival extension, monetary modeling, or held-out evaluation in this milestone.
