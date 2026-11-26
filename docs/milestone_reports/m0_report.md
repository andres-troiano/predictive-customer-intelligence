# M0 Report — Dataset Feasibility

**Project:** Predictive Customer Intelligence  
**Report date (UTC):** 2026-11-26  
**Protocol:** `docs/m0_dataset_feasibility.md`  
**Parent design:** `docs/project_design.md`  
**Recommendation:** `conditional go`

---

## 1. Executive recommendation

**Decision recommended to the owner:** `conditional go`

Local authorized KKBox transaction and membership files were verified and the full M0 audit runner completed (packages M0.1–M0.6). Empirical evidence supports a defensible path to the intended restricted-horizon payment and first-churn study **if** the owner accepts the bounded conditions below. This is not automatic permission to start M1.

### Conditions / owner decisions required

1. **Publication compatibility (hard portfolio gate):** Rules §7.A permits competition/forums/**academic research and education**; §7.B forbids redistributing the Data; aggregate metrics/figures remain an **unresolved interpretation**. Owner must decide what may be published.
2. **Working acquisition population:** Prefer **Population C** (registration during observed coverage + first pay on/after registration). Population A shows a large 2015-01 left-censoring spike and is not true acquisition. Approve C (or an explicit episode-based fallback).
3. **Payment semantics for M1:** Adopt an explicit rule for cancels, exact duplicates, and same-day multiplicity (see §3). Provisional diagnostic rule is not an approved production contract.
4. **Reactivation / structured CLV:** In an H180-mature Population C sample, ~43% of provisionally confirmed first churners reactivate; ~3.4% of H180 payment-candidate amount occurs after churn confirmation. Owner should decide whether structured first-churn monetization is in scope or survival + direct CLV remain separate.
5. **Membership features:** Use `registration_init_time` as historically dated; treat `city` / `bd` / `gender` / `registered_via` as **unsafe** point-in-time features unless availability can be established.
6. **Temporal protocol:** Approve the calendar-cutoff 180-day plan in §6 (not a naive acquisition-month train/test split).

Do **not** start M1 until these are reviewed.

---

## 2. Source inventory, coverage and licensing

### 2.1 Local files (observed)

| File | Size (bytes) | SHA-256 | Empirical txn date range |
|---|---:|---|---|
| `transactions.csv` | 1,729,298,376 | `537c269140742fc7…adddef` | 2015-01-01 → 2017-02-28 |
| `transactions_v2.csv` | 115,394,513 | `1d3015e32ed1661e…c6ea36` | 2015-01-01 → 2017-03-31 |
| `members_v3.csv` | 427,921,437 | `5bacf7d28ee97b7f…89edd` | registrations 2004-03-26 → 2017-04-29 |

Artifacts: `artifacts/m0/file_inventory.json`.

Schemas match the competition data dictionary (9 txn columns; 6 members_v3 columns). No null key fields in transactions (`msno`, dates).

### 2.2 Cross-file overlap and combination

| Metric | Value |
|---|---:|
| v1 rows | 21,547,746 |
| v2 rows | 1,431,009 |
| Exact payload overlap (v1 ∩ v2) | **0** |
| v2 rows on/before 2017-02-28 | 361,187 |
| v2 rows after 2017-02-28 | 1,069,822 |

**Finding:** `transactions_v2.csv` is **not** March-only. It adds March 2017 coverage **and** additional earlier history with **no exact payload duplication** against v1. Blind “v2 = March append” is false.

**Recommendation:** Keep both files (`UNION ALL`). Exact cross-file dedupe changes payment-candidate totals by ~0.008% (immaterial). Do not drop pre-March v2 rows.

Combined empirical coverage: **2015-01-01 to 2017-03-31**, matching documented cluster bounds. Provisional administrative observation end = **2017-03-31** (completeness of the final month is not independently certified).

### 2.3 Licensing

Unchanged from prior review: overall status **`restricted`**. Local research after rule acceptance is supported by §7.A; redistribution of Data is forbidden; portfolio/aggregate publication needs owner judgment. Artifact: `artifacts/m0/licensing_assessment.json`.

---

## 3. Structural and monetary integrity

### 3.1 Scale

| Metric | Value |
|---|---:|
| Transaction rows (combined) | 22,978,755 |
| Distinct txn customers | 2,426,143 |
| Payment-candidate rows (`amount>0` & `not cancel`) | 21,115,210 |
| Cancel rows | 891,984 |
| Cancel rows with `amount>0` | 645,221 |
| Zero-amount rows | 1,218,324 |
| Negative amounts | 0 |
| Expire \< txn date | 158,766 |
| Members rows / distinct | 6,769,473 / 6,769,473 (no duplicate keys) |
| Txn customers unmatched to members | 437,810 |
| First-pay customers missing members | 205,911 |

Currency documented as **NTD**.

### 3.2 Monetary rule materiality (provisional comparisons)

| Rule / quantity | Sum (NTD) | vs payment-candidate |
|---|---:|---:|
| All row amounts | 3,462,074,221 | — |
| Payment-candidate (`>0`, not cancel) | 3,369,071,981 | baseline |
| Cancel rows with amount \> 0 | 93,002,240 | **+2.76%** if wrongly included |
| After within-file exact dedupe (all amounts) | 3,461,730,433 | −0.01% |
| Payment-candidate after cross-file exact dedupe | 3,368,800,029 | −0.008% |

**Interpretation:** Cancel positive amounts are material if misclassified as payments. Exact duplicates are not. Recorded `actual_amount_paid` remains a proxy, not verified cash.

### 3.3 Same-day ordering

| Metric | Value |
|---|---:|
| Customer-days with \>1 txn | 289,730 |
| Rows on those days | 616,675 |
| Customer-days with distinct same-day payloads | 289,472 |
| Share of payment-candidate amount on multi-txn days | **1.76%** |

Same-day order has **no time-of-day**. Affects lifecycle reconstruction more than aggregate payment sums. M1 needs an explicit non-authoritative tie-break and should not collapse distinct same-day payloads solely for state snapshots.

### 3.4 Expire-date anomalies

| Anomaly | Rows |
|---|---:|
| Expire before 2015-01-01 | 9,840 |
| Expire = 1970-01-01 | 1,776 |
| Expire after 2018-12-31 | 9,718 |
| Expire before transaction_date | 158,766 |

Lifecycle code must treat extreme expires as invalid/adjustments, not trusted entitlement ends.

### 3.5 Membership attribute timing

- `registration_init_time`: dated; usable for acquisition logic with care.
- `city`, `bd`, `gender`, `registered_via`: undated snapshots; **exclude from landmark features** unless historical availability is established.
- Gender missing ≈ 4.43M; implausible `bd` ≈ 4.55M — poor quality even if timing were solved.

Artifacts: `artifacts/m0/structural_monetary_summary.json`, `plan_distribution_top30.csv`, `monthly_transaction_volumes.csv`.

---

## 4. Acquisition and cohort feasibility

Provisional payment-candidate definition used throughout: `actual_amount_paid > 0 AND is_cancel = 0`.

| Population | Definition | Customers | Notes |
|---|---|---:|---|
| **A** | First observed payment-candidate | 1,790,041 | Huge 2015-01 spike (529,080) → left-censoring / stock, not new acquisition |
| **B** (90d washout) | First pay after obs_start+90d | 1,100,006 | Reduces early pile-up; still not proven new acquisition |
| **C** | Reg in [obs_start, obs_end] and first pay ≥ reg | **661,238** | Preferred working definition |

Washout sensitivity (Population B-style): 30d → 1,366,432; 60d → 1,211,915; 90d → 1,100,006; 180d → 986,930.

Population C: median reg→pay lag **0 days** among C-eligible; mean ≈ 34 days. Across all member-matched first pays (not only C), p50 lag is 416 days — many customers registered long before first **observed** payment (supports not treating A as true acquisition).

**Recommendation:** Working acquisition population = **C**. If the owner wants broader coverage, use B with explicit language that the estimand is “newly observed paid subscription after washout,” not proven acquisition.

Artifacts: `artifacts/m0/acquisition_population_summary.json`, `cohort_counts_population_{A,B,C}.csv`, `washout_sensitivity.json`.

---

## 5. Lifecycle feasibility (provisional, non-authoritative)

Sample: **2,957** deterministic H180-mature customers under Population C (seed 42; full histories retained). Private traces: `artifacts/m0/private/` (git-ignored).

| Metric | Value |
|---|---:|
| Confirmed first churn (provisional 30d grace) | 1,579 (53.4% of sample) |
| Reactivated among confirmed | 672 (42.6% of confirmed) |
| Reactivation delay after confirmation (p50 / p90 / mean) | 31 / ~172 / ~79 days |
| Share of H180 payment-candidate amount after confirmation | **3.40%** |
| Right-censored grace / still unascertainable | 1,378 |
| Grace=45 sensitivity: confirmed / reactivated / post-conf share | 1,461 / 619 / 2.9% |

**Edge-case implications:** Cancel ≠ churn (documented + synthetic tests). Same-day ties unresolved. Extreme expires require cleaning. Post-confirmation payments are a minority of H180 value but reactivation among churners is common — a first-episode-only structured payment model would omit a non-zero economic component and a large behavioral share of churners.

**Structured CLV viability:** Technically possible under provisional rules, but **not assumed superior**. Given reactivation frequency, V1 should keep survival and direct payment models as complementary analyses unless the owner explicitly accepts a reactivation-aware structured formulation (still without multi-state scope expansion by default).

Artifacts: `artifacts/m0/lifecycle_sample_summary.json`, `lifecycle_status_counts.csv`, `lifecycle_economics_deidentified.csv`.

---

## 6. Temporal evaluation feasibility

### 6.1 Maturity (Population C; observation end 2017-03-31)

- Full months with mature H180 labels (month-end+180 ≤ obs end, n≥1000): **21 months** (through 2016-09).
- Latest acquisition with mature H180 label: **2016-10-02**.
- 2016-10 is only **partially** mature (1,552 C customers) — do not treat as a full cohort.
- H90 yields **24** full mature months (through 2016-12).

Naive acquisition-month train/test splits are **chronologically insufficient** for H=180: landmark dates for later cohorts can occur before earlier cohorts’ labels mature.

### 6.2 Concrete dated proposal — primary H=180 (Population C)

Administrative observation end: **2017-03-31**.

**Cutoff 1 (validation / early chronological evaluation)**

| Item | Date / window |
|---|---|
| Model fit date | **2016-06-01** |
| Validation evaluation start | **2016-07-15** |
| Train acq end (labels mature by fit) | ≤ **2015-12-04** |
| Eval acq window (landmarks ≥ 2016-07-15, H180 mature) | **2016-06-15 → 2016-10-02** |

**Cutoff 2 (held-out test after selection)**

| Item | Date / window |
|---|---|
| Refit / selection date | **2016-09-01** |
| Prior fit date | **2016-08-01** |
| Train acq end (labels mature by 2016-08-01) | ≤ **2016-03-05** |
| Held-out eval acq window (both L30 & L60 after selection; H180 mature) | **2016-08-02 → 2016-10-02** |

Constraints satisfied under this calendar-cutoff design:

- training labels ≤ fit date  
- held-out predictions after selection  
- complete test payment follow-up ≤ observation end  
- same customers usable at L30 and L60 (`acq ≥ selection − 30`)  
- two chronological cutoffs available  

**90-day fallback:** Also feasible with a wider held-out acq window through **2016-12-31**. Not required if the 180-day calendar above is approved; retain as contingency.

Artifact: `artifacts/m0/temporal_split_proposal.json`, `cohort_maturity_population_{A,C}.csv`.

---

## 7. Computational feasibility

| Resource | Measurement |
|---|---|
| Host | macOS arm64, 10 CPUs, 16 GB RAM |
| Disk free (at run) | ~230 GB |
| Raw inputs | ~2.16 GB |
| Interim Parquet `transactions_all` | ~1.14 GB |
| Ingest + Parquet write | ~7.6 s |
| Full audit wall time | ~24–29 s |
| Peak RSS (audit process) | ~6.0–6.5 GB |

Full-data local DuckDB processing is practical. No sampling required for aggregate diagnostics; lifecycle used deterministic customer-level sampling with full histories. No distributed compute needed for M1 at this scale.

Artifact: `artifacts/m0/resources.json`.

---

## 8. Recommended design-parameter updates (for owner approval)

| Parameter | Provisional design | M0 empirical recommendation |
|---|---|---|
| Dataset | KKBox txn + members | **Go**, with restricted publication handling |
| Population | Newly paid customers | **Population C** as working definition |
| Horizon / landmarks | 180 / 30 & 60 | **Retain**; calendar-cutoff evaluation required |
| 90-day fallback | Contingent | Feasible; keep in reserve |
| Economic target | Sum recorded payments H days | Retain NTD payment-candidate proxy; freeze cancel/dupe/same-day rules in M1 |
| Churn definition | 30-day post-expire | Aligns with docs; handle expires/cancels/same-day explicitly |
| Structured CLV | Compare if defensible | **Conditional** — reactivation common; quantify omitted post-confirmation ~3% H180 amount under provisional rules |
| Membership features | Historically available only | **registration_init_time only** among members fields for PIT use |

No silent changes were made to owner-authored specifications.

---

## 9. Package status

| Package | Status |
|---|---|
| M0.1 Access / provenance / coverage | **ok** |
| M0.2 Structural / monetary | **ok** |
| M0.3 Acquisition / cohorts | **ok** |
| M0.4 Lifecycle feasibility | **ok** (sample-based provisional) |
| M0.5 Temporal evaluation | **ok** (180 & 90 feasible under calendar cutoffs) |
| M0.6 Computational | **ok** |

---

## 10. Validation, reproduction, artifacts

### Commands

```bash
uv sync --extra dev
uv run pytest -q
uv run python scripts/run_m0_audit.py
```

### Validations performed

- Reconciled row/customer counts by source and combined.
- Cross-file exact payload overlap = 0; quantified additional v2 history.
- Join multiplicity / unmatched members measured.
- Monetary alternative rules quantified (cancel inclusion, exact dedupe).
- Same-day multiplicity and payment share measured.
- Cohort maturity tables for Populations A and C checked against obs end 2017-03-31.
- Temporal constraints re-derived under calendar-cutoff logic (naive month split rejected).
- Lifecycle unit tests on synthetic fixtures (10 pytest tests passed) + empirical sample under provisional rules.
- Sampling: deterministic `hash(msno||seed)` with full-history retention; private artifacts excluded from VCS via `.gitignore`.
- Credentials / raw data / parquet / customer-level traces not for commit.

### Key artifacts (`artifacts/m0/`)

- `m0_run_summary.json` — run status, recommendation, metric snapshot  
- `file_inventory.json`, `licensing_assessment.json`, `documented_source_semantics.json`  
- `structural_monetary_summary.json`, `monthly_transaction_volumes.csv`, `plan_distribution_top30.csv`  
- `acquisition_population_summary.json`, `washout_sensitivity.json`, `cohort_counts_population_*.csv`  
- `lifecycle_sample_summary.json`, `lifecycle_status_counts.csv`, `lifecycle_economics_deidentified.csv`  
- `cohort_maturity_population_*.csv`, `temporal_split_proposal.json`  
- `resources.json`  
- `private/` — customer-level traces (local only)

Aggregate artifacts may still be restricted under competition rules; treat publication as owner-gated.

---

## 11. Remaining uncertainties

- Whether portfolio publication of aggregates is permitted.
- True acquisition vs first observed paid subscription (mitigated by C, not eliminated).
- Authoritative same-day ordering (impossible from source).
- Final payment eligibility contract (cancels, adjustments, plan changes).
- Whether 2017-03 is fully “complete” coverage or only last observed txn month.
- Population generalization of lifecycle sample estimates (n≈3k H180-mature C customers).
- Optimal structured monetization form given reactivation.

---

## 12. Deviations from protocol

1. Initial blocked report superseded after owner data placement.  
2. Temporal proposal redesigned from naive cohort-month split to **calendar-cutoff** evaluation after critical review showed chronological constraint failures.  
3. Lifecycle economics estimated on a deterministic sample (protocol-allowed), not full-population episode reconstruction.  
4. No dbt, no model training, no M1 start, no commit/push.

---

## 13. Conclusion

M0 is **complete with empirical evidence** sufficient for an owner-reviewed gate decision. Recommended outcome: **`conditional go`** on KKBox for the V1 design, subject to the publication, population, payment-semantics, reactivation, membership-feature, and temporal-protocol decisions above.

**Stop here for owner review. Do not begin M1 until approval.**
