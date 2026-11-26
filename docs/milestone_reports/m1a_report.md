# M1.A — Source Normalization & Payment Events

**Status:** Complete; awaiting owner review before M1.B.  
**Parent design:** `docs/project_design.md` §§3.1, 3.3.1, 6, 7, 10  
**Config:** `configs/m1a.json`  
**Artifacts:** `artifacts/m1a/` (aggregate only; customer-level outputs remain local)

## 1. Implemented analytical model

| Model | Grain | Keys | Materialization | Role |
|---|---|---|---|---|
| `stg_transactions` | One ingested source row | `(source_file, source_row_number)` | view | Type/date normalization, DQ flags; preserves cancellations, zeros, expire anomalies |
| `stg_members` | One membership row | `msno` (unique) | view | Registration parse + coverage flag; undated attrs retained for audit only |
| `int_transactions_deduplicated` | One exact payload within `source_file` | payload + `source_file` | table | Within-file exact dedupe; provenance via min row + `source_row_numbers` |
| `int_payment_events` | One recorded eligible payment | survivor provenance | table | `actual_amount_paid > 0 AND is_cancel = 0` after dedupe; NTD recorded amounts |
| `int_negative_amount_quarantine` | Negative-amount survivors | survivor provenance | table | Quarantine for review (none on pinned inputs) |
| `int_customer_acquisition` | One customer with ≥1 eligible payment | `msno` | table | First eligible payment over **full** history before registration filters |
| `dim_customers` | One Population C customer | `msno` | table | Matched membership, registration in coverage, first pay ≥ registration |

**Contracts applied**

- Combine `transactions.csv` ∪ `transactions_v2.csv` with `UNION ALL`; retain v2 historical rows.
- Exact dedupe **within file only**; distinct same-day payloads kept.
- Payment terminology: **recorded eligible payments (NTD)** — not cash receipts, revenue, or profit.
- Invalid/anomalous expiration dates do **not** invalidate monetary eligibility.
- Ambiguous same-day first payments: `first_payment_day_ambiguous = true`; no authoritative first plan assigned.
- Undated membership fields are not treated as historical predictive features.

## 2. Source and monetary reconciliation

Pinned source identity (SHA-256, size, row counts) matches the M0 inventory.

| Source | Rows | Match |
|---|---:|---|
| `transactions.csv` | 21,547,746 | yes |
| `transactions_v2.csv` | 1,431,009 | yes |
| Combined (`UNION ALL`) | 22,978,755 | yes |
| `members_v3.csv` | 6,769,473 | yes; `msno` unique |

| Monetary quantity (NTD) | M1.A | M0 target | Δ |
|---|---:|---:|---:|
| Payment-candidate sum (raw staged) | 3,369,071,981 | 3,369,071,981 | 0 |
| Recorded eligible payments after within-file dedupe | 3,368,800,029 | 3,368,800,029 | 0 |

Cross-file exact payload overlap: **0** (matches M0).

## 3. Deduplication results

| Metric | Value |
|---|---:|
| Exact duplicate groups within file | 3,222 |
| Extra rows removed | 3,339 |
| Deduplicated transaction rows | 22,975,416 |
| v1 groups / rows removed | 3,222 / 3,339 |
| v2 groups / rows removed | 0 / 0 |

Customer-days with multiple distinct post-dedupe transactions: 289,472.  
Customer-days with multiple eligible payments: 76,819 (164,623 eligible payment rows on those days).

## 4. Population C

First eligible payment customers: **1,790,041**.

| Exclusion / outcome | Count |
|---|---:|
| Missing membership | 205,911 |
| Invalid registration parse | 0 |
| Registration outside observed coverage (2015-01-01–2017-03-31) | 922,860 |
| First pay before registration (within coverage) | 32 |
| **Population C** | **661,238** |

Δ vs M0 provisional Population C: **0**. Monthly acquisition counts match `artifacts/m0/cohort_counts_population_C.csv`.

Ambiguous first-payment day (distinct eligible payloads on acquisition date): 11,655 overall; **3,922** in Population C.

Eligible payments with expiration anomalies retained as payments: 13,823.

## 5. Data-quality findings

- No transaction/registration date parse failures on pinned inputs.
- Negative amounts: **0** (quarantine empty).
- Expire-before-transaction rows: 158,766 (flagged; not used to drop payments).
- Membership join multiplicity: max 1 row per `msno`.
- Cancels and zero amounts remain in the transaction foundation; excluded only from payment sums.

## 6. Tests and validation

- dbt schema/singular tests: payment positivity, no cancels in payments, dedupe conservation, Population C registration consistency, member uniqueness.
- Synthetic pytest suite (`tests/test_m1a_synthetic.py`, fixtures under `tests/fixtures/m1a/`): provenance, within-file dedupe, same-day retention, eligibility, expire-anomaly independence, Population C exclusions, monthly counts.
- Full suite: **21 passed**.

## 7. Execution time and resources

| Step | Seconds (approx.) |
|---|---:|
| Ingestion → Parquet | 8.1 |
| dbt build (+ tests) | 16.6 |
| Reconciliation | 2.9 |
| **End-to-end** | **27.6** |

Local environment: macOS arm64, Python 3.11, 10 CPUs, 16 GB RAM, DuckDB 2.0.1, dbt-core 1.12.7 / dbt-duckdb 1.11.1. Full-data processing is practical without sampling.

## 8. Reproduction

```bash
uv sync --extra dev
# Place pinned KKBox CSVs under data/raw/kkbox/ (see README)
uv run python scripts/run_m1a.py
uv run pytest -q
```

Outputs: interim Parquet + `data/interim/m1a/m1a.duckdb` (git-ignored); aggregate diagnostics under `artifacts/m1a/`.

## 9. Limitations and decisions for M1.B

1. **Same-day ordering** — deterministic row order is provenance only; M1.B needs an explicit non-authoritative tie-break for entitlement/episode reconstruction (3,922 Population C acquisitions are first-day ambiguous).
2. **Lifecycle semantics** — entitlement, grace, churn confirmation, reactivation, and censoring remain M1.B contracts.
3. **Cancel rows** — retained for lifecycle adjustment; not modeled as refunds.
4. **Expiration anomalies** — flagged for lifecycle quality rules; must not leak into monetary invalidation.
5. **No authoritative first plan** when first-day payments are ambiguous — M1.B/C should not invent one.
6. **Population C ≠ proven true acquisition** — disclosure unchanged from design §3.1.

**Stop:** M1.A complete for owner review. Do not begin M1.B until approved.
