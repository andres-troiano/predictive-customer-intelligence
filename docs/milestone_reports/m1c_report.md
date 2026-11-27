# M1.C — Point-in-Time Analytical Datasets

**Status:** Complete; awaiting owner review for M1 closure.  
**Depends on:** M1.A; corrected M1.B (acquisition-anchored lifecycle).  
**Config:** `configs/m1c.json`  
**Protocol:** `docs/evaluation_protocol.md`  
**Artifacts:** `artifacts/m1c/` (aggregates only)  
**Customer-level outputs:** `data/interim/m1c/` (local; unpublished)

## 1. Implementation summary

Constructed reproducible L30/L60 landmark records for all Population C customers using prefix replay from the validated M1.B engine (`as_of` / `transaction_date <= T`). No customer-day panel.

| Entity | Grain | Contents |
|---|---|---|
| `landmarks.fct_customer_landmarks` | `(msno, landmark_days)` | Eligibility flags, features, monetary labels, survival fields |
| `marts.mart_clv_landmarks` | same | Features + monetary labels |
| `marts.mart_survival_landmarks` | same | Features + survival fields |
| `meta.temporal_partitions` / `meta.acquisition_cohorts` | aggregates | Split / cohort scaffolding |

**Separated conditions (not conflated):** observable landmark eligibility; monetary-label maturity; survival risk-set eligibility; structured-comparator eligibility; outcome ascertainment / quality.

**Features:** compact set from observable prefixes only (registration lag, payment aggregates, plan attributes when unambiguous, cancel/renewal/plan-change history, landmark state, remaining entitlement, prior episodes, prefix-only quality flags). Catalog: `artifacts/m1c/feature_catalog.json`. Missingness preserved; no learned preprocessing.

**Out of scope (honored):** no model training; no M2 analysis; no hazard expansion / IPCW / encoders; Population C and payment contract unchanged; owner specs and historical reports untouched; no git staging/commit/push.

## 2. Validation

### 2.1 Synthetic suite

`tests/test_m1c_landmarks.py` — **18** cases covering one-row grain, prefix feature availability, payment disjointness and reconciliation, null immature targets, churned retention, acquisition-anchored risk set, grace and expire-on-landmark handling, positive durations / confirmation, unconfirmed-event rule, prefix invariance, partition disjointness, label-availability flags, identical monetary maturity across landmarks, point-in-time structured eligibility, ambiguous plan nulls, and M1.A/B contract regression.

### 2.2 Full pytest

**69 passed** (includes M0 provisional/config/temporal + M1.A + M1.B + M1.C).

### 2.3 Why the suite went from 41 → 39 after the M1.B review

| Report | Count | Composition |
|---|---:|---|
| M1.B initial report | **41** | Prior M1.A baseline plus lifecycle tests written against pre-correction semantics |
| M1.B targeted review | **39** | **9** M1.A synthetic + **30** rewritten M1.B lifecycle cases |

Two obsolete lifecycle assertions that encoded incorrect **historical-episode “reactivated”** / pre-correction expectations were removed or consolidated when tests were rewritten for acquisition-anchored outcomes and cancel non-initiation. Regression coverage of entitlement walking, grace boundaries, ordering sensitivity, prefix invariance, and M1.A monetary invariants was preserved in the 30 rewritten cases (see `tests/test_m1b_lifecycle.py`). The present workspace collects additional M0 provisional / config / temporal tests beyond that 39-count reporting baseline; M1.C adds 18 landmark tests without dropping the M1.A/B cases.

### 2.4 Empirical integrity (Population C)

| Check | Result |
|---|---|
| Rows / customers | 1,322,476 / 661,238 |
| Duplicate `(msno, landmark)` | **0** |
| Monetary reconciliation failures | **0** |
| Immature remaining coerced to zero | **0** (targets null) |
| Non-positive survival durations | **0** |
| Train / validation / held-out customer overlap | **0** |
| Identical H180-mature monetary customers L30↔L60 | **514,541** (symmetric difference 0) |
| L30 reactivated (all Pop C) | **0** (matches corrected M1.B) |
| H180-mature remaining totals | L30 **214,095,574** / L60 **168,093,046** NTD (exact M1.B match) |

## 3. Bounded empirical diagnostics

### 3.1 Landmark states (all Population C)

| State | L30 | L60 |
|---|---:|---:|
| active | 624,943 | 519,975 |
| in_grace | 13,106 | 79,814 |
| confirmed_churned | 0 | 9,907 |
| reactivated | 0 | 577 |
| unresolved | 1 | 1 |
| beyond_observation_end | 23,188 | 50,964 |

### 3.2 Eligibility counts

| Landmark | Observable | Monetary mature | Survival risk set | Expire-on-landmark excluded | Structured comparator |
|---|---:|---:|---:|---:|---:|
| L30 | 638,050 | 514,541 | 484,769 | 140,174 | 393,278 |
| L60 | 610,274 | 514,541 | 487,455 | 32,520 | 400,218 |

Expire-on-landmark exclusions are large at L30 because many 30-day plans expire exactly on `acq+30`. Active count includes those rows; the initial survival risk set requires expire **strictly after** T (`624,943 − 140,174 = 484,769`).

Among H180-mature customers, survival risk / structured: L30 **391,310 / 317,852**; L60 **408,742 / 334,852**.

### 3.3 Partitions (per landmark; customers = records/1 at each L)

| Partition | Customers | L30 survival | L30 structured | L60 survival | L60 structured |
|---|---:|---:|---:|---:|---:|
| Initial train | 51,418 | 35,477 | 17,434 | 37,810 | 18,090 |
| Validation | 63,921 | 50,484 | 44,083 | 52,065 | 45,072 |
| Held-out | 80,799 | 61,704 | 51,771 | 67,431 | 58,024 |
| Outside primary | 465,100 | 337,104 | 279,990 | 330,149 | 279,032 |

July–August held-out coverage sensitivity: **59,085** customers (of 80,799 held-out).

All initial-train monetary labels available at 2015-11-01; all validation monetary labels available at 2016-07-01.

### 3.4 Survival outcome quality (risk-set members and exclusions)

Primary admin ascertainment cutoff: **2017-03-01**. Confirmed events within residual H150 are labeled only when confirmation ≤ cutoff. Unconfirmed effective churns are not events; unresolved / incomplete-grace histories are not event-free.

### 3.5 Remaining payments by observable landmark state (H180-mature)

Completes the post-churn remaining-payment decomposition:

| State | L30 N | L30 remaining NTD | L60 N | L60 remaining NTD |
|---|---:|---:|---:|---:|
| active | 502,957 | 212,066,627 | 436,878 | 159,328,872 |
| in_grace | 11,583 | 2,028,500 | 67,947 | 8,097,801 |
| confirmed_churned | 0 | 0 | 9,428 | 585,545 |
| reactivated | 0 | 0 | 287 | 80,530 |
| unresolved | 1 | 447 | 1 | 298 |
| **Total** | **514,541** | **214,095,574** | **514,541** | **168,093,046** |

Development-cohort (train∪validation) breakdown is in `artifacts/m1c/monetary_diagnostics.json`.

### 3.6 Same-day ordering sensitivity

Existing policies only (`cancel_before_renew` vs `renew_before_cancel`):

| Effect | N |
|---|---:|
| Same-day multi-event customers | 51,970 |
| L30 survival-risk eligibility changed | 3,491 |
| L60 survival-risk eligibility changed | 1,522 |
| M1.B L30 first-episode active changed (prior export) | 3,819 |
| M1.B monthly structured eligibility changed | 3,696 |

L60 eligibility sensitivity was not separately exported in M1.B; M1.C reports both landmarks.

### 3.7 Feature missingness (selected)

Most features fully observed. Notable null rates: `remaining_entitlement_days` 13.4% (non-active first-episode); `observable_plan_*` ≈ 0.7–1.0% (ambiguity / unavailable).

## 4. Resources

| Item | Value |
|---|---|
| Wall time | ≈ 505 s (~8.4 min) |
| Engine | Python prefix replay + DuckDB materialization |
| Local DB | `data/interim/m1c/m1c.duckdb` |
| Parquet parts | 14 under `data/interim/m1c/` |

## 5. Remaining uncertainties

1. Same-day order remains policy, not chronology (~3.5k L30 risk-set flips among same-day customers).
2. Expire-equals-landmark exclusion is large at L30; alternative inclusive-active definitions would change the risk set and must not be swapped without protocol revision.
3. Unconfirmed / unresolved survival outcomes require conservative handling; counts are flagged in diagnostics.
4. Structured eligibility uses **current** unambiguous plan at T (stricter than M1.B’s acquisition-day plan diagnostic).
5. Held-out labels are materialized locally for integrity only — still reserved for final evaluation.

## 6. Reproduction

```bash
uv sync --extra dev
uv run python scripts/run_m1a.py   # if needed
uv run python scripts/run_m1b.py   # if needed
uv run python scripts/run_m1c.py
uv run pytest -q
```

Aggregates: `artifacts/m1c/`. Protocol: `docs/evaluation_protocol.md`.

## 7. Recommendation

**Approve M1.C and close M1 as a whole**, contingent on owner acceptance of:

- the frozen evaluation protocol,
- expire-strictly-after-landmark survival risk-set rule and its L30 impact,
- structured eligibility based on observable current 30-day plan,
- held-out reservation rules.

Do **not** begin M2 until owner approval.
