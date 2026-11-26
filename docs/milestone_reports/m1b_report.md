# M1.B — Subscription Lifecycle Reconstruction

**Status:** Complete; awaiting owner review before M1.C.  
**Parent design:** `docs/project_design.md` §§3.3, 3.3.2, 6, 7, 10  
**Depends on:** M1.A (`docs/milestone_reports/m1a_report.md`) — monetary contract and Population C unchanged  
**Config:** `configs/m1b.json`  
**Artifacts:** `artifacts/m1b/` (aggregates only)

## 1. Lifecycle contract

### 1.1 Documented source semantics (facts)

| Topic | Documented content | Source |
|---|---|---|
| Churn | No new valid service subscription within 30 days after current membership expires | KKBox competition data documentation |
| Cancellation | `is_cancel` marks an active cancellation in the transaction; **not** automatically churn; may reflect plan changes | KKBox documentation; echoed by pycox notes |
| Expiration field | `membership_expire_date` is the membership expiration associated with the transaction | KKBox documentation |
| Observation window | Transactions through 2017-03-31 on the pinned v1∪v2 inputs | M0/M1.A inventory |

Methodological references (pycox `from_kkbox.py`, Databricks churn prep notebooks) were consulted as **guidance only**. They are not authoritative for this project’s estimand. Notable differences: pycox drops `expire < transaction_date` rows and builds recurrent-event survival labels; this project keeps invalid-expire events flagged, anchors first-paid analysis on Population C acquisition, and separates effective vs confirmation times.

### 1.2 Project-specific assumptions (M1.B working contract)

| Topic | Contract |
|---|---|
| Grace | 30 days; renewal on `expire + 30` is **within** grace (inclusive) |
| Entitlement updates | Non-cancel valid events extend `current_expire = max(current_expire, event.expire)`. Cancel valid events **set** `current_expire = event.expire` (may shorten) |
| Zero-payment non-cancel | May update entitlement |
| Eligible payments | Unchanged from M1.A; used for monetary diagnostics only |
| Valid expire for entitlement | Parseable; `expire >= transaction_date`; `expire ∈ [2015-01-01, 2030-12-31]`. Invalid events do not fabricate intervals |
| Same-day primary policy | `cancel_before_renew`, then expire ascending, longer plan/amount, provenance. **Not** true intra-day chronology |
| Same-day sensitivity | Alternative `renew_before_cancel` on customers with multi-event days |
| Episode start | First entitlement-valid event of the episode |
| Episode end / churn | No entitlement-valid non-gap renewal with `txn_date <= expire+30` ⇒ effective churn = expire; confirmation = expire+30 |
| Reactivation | Next entitlement-valid event after confirmation; need **not** be a positive payment |
| Acquisition anchor | Population C `acquisition_date` from M1.A; pre-acquisition entitlement flagged, not redefined as acquisition |
| Admin end | 2017-03-31 |
| Date convention | Inclusive calendar dates; end-of-day state after applying same-day ordered events |
| Censoring classes | `active_at_observation_end`; `incomplete_grace_at_observation_end`; `confirmed_churn`; unresolved invalid-expire histories |
| As-of / prefix | Observable state at cutoff `T` uses only events with `transaction_date <= T` |

## 2. Algorithm and analytical entities

Stateful reconstruction is implemented in Python (`src/customer_intelligence/lifecycle/`) for testability. dbt materializes normalized events.

| Entity | Grain | Keys | Role |
|---|---|---|---|
| `int_subscription_events` (dbt) | One deduplicated transaction | `(source_file, representative_source_row_number)` | Event classification + entitlement validity flags |
| `int_entitlement_intervals` | One entitlement update interval | `(msno, episode_id, interval_id)` | Coverage claimed after each valid update |
| `int_subscription_episodes` | One episode | `(msno, episode_id)` | Start, last expire, effective/confirmation/reactivation, status |
| `int_customer_lifecycle` | One Population C customer | `msno` | First-paid episode summary, unresolved flags, same-day sensitivity |

No customer-day panel is materialized. As-of queries replay the deterministic engine with `as_of=T` (prefix invariance).

## 3. Tests and validation

Synthetic suite `tests/test_m1b_lifecycle.py` covers: regular/advance renewal, grace/boundary/after-grace, cancel shortening, same-day cancel+renew, zero-payment renewal, multi same-day payments, prepaid plans, invalid expire, pre-acquisition entitlement, effective vs confirmation, admin censoring, incomplete grace, multiple episodes, prefix invariance before later cancel/renewal/confirmation, ordering sensitivity, zero-payment reactivation.

Full pytest: **41 passed**.

M1.A invariants verified before reconstruction: Population C **661,238**; recorded eligible payments **3,368,800,029** NTD; deduplicated transactions **22,975,416**.

## 4. Empirical diagnostics (full Population C)

| Metric | Value |
|---|---:|
| Customers | 661,238 |
| Episodes | 807,157 |
| Entitlement intervals | 5,864,253 |
| Unresolved customers | 0 |

**Episodes per customer:** 1: 544,376; 2: 94,822; 3: 16,498; ≥4: 5,542.

**Episode status (all episodes):** active at obs end 463,795; confirmed churn 317,774; incomplete grace 25,588.

**First-episode status (customers):** active 400,021; confirmed churn 242,762; incomplete grace 18,455.

### 4.1 Same-day sensitivity

| Quantity | Value |
|---|---:|
| Customers with same-day multi-events | 51,970 |
| Episode signature changes under alternative policy | 6,673 |
| Share changed among same-day multi | 12.8% |
| Share of Population C | 1.0% |

Primary policy retained: `cancel_before_renew`. Alternative differences are bounded; M1.C should treat same-day-sensitive customers as a documented quality stratum where needed.

### 4.2 H180 fixed-horizon churn / reactivation

| Quantity | Full Pop C | M0 targeted-review sample (n=3,000) |
|---|---:|---:|
| Confirmed first churn within H180 | 24.96% | 28.2% |
| Reactivation within H180 \| confirmed | 29.58% | 28.8% |
| Reactivation any follow-up \| confirmed-in-H180 | 46.0% (75,928/165,074) | 44.3% |
| Post-effective-churn payments / H180 payments | 3.16% | 3.41% |
| Post-confirmation payments / H180 payments | 3.16% | 3.40% |

Post-effective and post-confirmation shares match because, under the contract, an entitlement-valid renewal inside grace continues the episode (so confirmed-churn paths have essentially no in-grace eligible payments).

Differences vs the M0 sample are expected: the sample was H180-mature only; M1.B reports all Population C; reconstruction rules are now explicit (inclusive grace, expire validity window, cancel-before-renew).

### 4.3 Landmark observable states and remaining value

Observable state uses prefix replay (no future transactions).

| State | L30 | L60 |
|---|---:|---:|
| Active | 615,127 | 512,672 |
| In grace | 12,703 | 78,133 |
| Confirmed churned | 0 | 9,590 |
| Reactivated (post-first-churn episode) | 10,219 | 9,879 |
| Beyond observation end | 23,188 | 50,964 |
| Unresolved | 1 | 0 |

Remaining H180 recorded eligible payments after landmark; share after first confirmation:

| Landmark | Remaining NTD | Post-confirmation / remaining |
|---|---:|---:|
| L30 | 241,732,340 | 5.65% |
| L60 | 185,825,825 | 7.31% |

Aligned in direction with M0 sample (~5.7% / ~7.2%). Landmark “reactivated” denotes customers already in a later episode by the landmark (not first-episode active).

## 5. M0 sample size note (2,957 vs 3,000)

The original M0 lifecycle write-up cited **2,957** H180-mature Population C customers. The targeted-review artifact and `lifecycle_sample_summary.json` use **n = 3,000**, seed 42, same H180-mature frame. The earlier shortfall came from the approximate hash-threshold sampler (`hash % 1e6 < n * 1e6 / N` then `LIMIT n`), which can return fewer than `n` before the limit when the threshold undershoots; the review run obtained a full 3,000. This is a sampling implementation detail, not evidence that M1.B logic “improved” the old sample.

## 6. Resources and reproduction

| Step | Seconds |
|---|---:|
| dbt `int_subscription_events` | ~6 |
| Population C reconstruction + diagnostics | ~530 |
| **End-to-end M1.B** | **~536** (~9 min) |

Environment unchanged from M1.A (local DuckDB, 16 GB RAM). Outputs under `data/interim/m1b/` (git-ignored).

```bash
uv sync --extra dev
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py
uv run pytest -q
```

## 7. Limitations and decisions for M1.C

1. Same-day order remains a deterministic policy, not chronology; ~1% of Population C is ordering-sensitive.
2. Landmark “reactivated” means a later episode has begun; first-episode risk sets must filter using contemporaneous episode id/status.
3. Incomplete grace at admin end (and at as-of cutoffs) must be censored explicitly in survival labels — not treated as event-free through confirmation.
4. H180 payment maturity ≠ H180+grace churn ascertainment.
5. Expire validity bounds are project rules; extreme but in-bounds expires remain.
6. Do not invent an authoritative first plan when acquisition-day payments are ambiguous (M1.A flag stands).

**Stop:** M1.B complete for owner review. Do not begin M1.C until approved.
