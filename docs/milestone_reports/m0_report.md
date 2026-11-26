# M0 Report — Dataset Feasibility

**Project:** Predictive Customer Intelligence  
**Report date (UTC):** 2026-11-26  
**Protocol:** `docs/m0_dataset_feasibility.md`  
**Parent design:** `docs/project_design.md`  
**Recommendation:** `blocked`

---

## 1. Executive recommendation

**Decision recommended to the owner:** `blocked`

M0 infrastructure is in place and competition rules/data documentation were inspected from official Kaggle sources. Empirical work packages M0.2–M0.5 could not execute because no authorized local copy of the required KKBox transaction/membership files is available in this environment, and unauthenticated download returns HTTP 401.

This report provides enough evidence for an owner-reviewed feasibility **process** decision (unblock access, then re-run), but **not** enough empirical evidence to pass the dataset feasibility gate. A completed blocker report is not a passed M0 gate.

### Decisions required from the owner

1. **Access:** Sign in to Kaggle, accept the [competition rules](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules), configure API credentials locally (`~/.kaggle/kaggle.json`; never commit), download/extract required files into `data/raw/kkbox/`, and re-run the audit.
2. **Publication scope:** Confirm whether the intended public portfolio use is covered by Rules §7.A (“academic research and education”), and how aggregate metrics/figures may be published given §7.B’s redistribution prohibition on the Data.
3. **Do not start M1** until a post-access audit yields an owner-approved `go` or `conditional go`.

---

## 2. Source inventory, coverage and licensing

### 2.1 Access status (observed facts)

| Check | Result |
|---|---|
| Local `data/raw/kkbox/` required files | **Absent** (`transactions.csv`, `transactions_v2.csv`, `members_v3.csv`) |
| Local Kaggle credentials (`~/.kaggle`) | **Not found** |
| Unauthenticated Kaggle API download probe | **HTTP 401 Unauthorized** |
| Data page gate (browser, 2026-11-26) | “To see this data you need to agree to the competition rules.” |
| License label on data page | “Subject to Competition Rules” |

Artifact: `artifacts/m0/file_inventory.json`, `artifacts/m0/m0_run_summary.json`.

### 2.2 Required files and documented roles

Listening logs are **out of V1 scope** and must not be downloaded for this milestone.

| File | Required for M0/V1 | Documented role (source docs) |
|---|---|---|
| `transactions.csv` | Yes | Transactions through **2017-02-28** |
| `transactions_v2.csv` | Yes | Refreshed 2017-11-06; transactions through **2017-03-31** |
| `members_v3.csv` | Yes | Membership attributes; replaces `members.csv`; **no** `expiration_date` |
| `members.csv` | No (optional inspect) | Includes undated `expiration_date` snapshot — unsafe as historical feature |
| `user_logs*.csv` | **No — do not download for V1** | Daily listening behavior |
| `train*.csv` | No | Competition churn labels; not the V1 estimand |

**File-combination recommendation (documented, not empirically verified):** use `transactions.csv` as primary pre-March history and `transactions_v2.csv` for March 2017 coverage **after** validating overlap/duplication; do **not** assume concatenation is correct. Prefer `members_v3.csv`.

### 2.3 Documented coverage hypothesis (not empirically verified)

From the official Data page / Data Extraction Details (access date 2026-11-26):

- Cluster log history described as **2015-01-01 to 2017-03-31**.
- Competition churn definition: no new valid subscription within **30 days** after membership expiration.
- `is_cancel` indicates active cancellation and **does not imply churn**.
- Currency for `plan_list_price` / `actual_amount_paid`: **NTD** (New Taiwan Dollar).

These remain **documented source semantics** until local row counts, date ranges, and discontinuities are measured.

### 2.4 Licensing / publication assessment

| Topic | Status | Evidence |
|---|---|---|
| Local use after rule acceptance for competition / forums / academic research & education | **Verified permission** (conditional on acceptance) | Rules §7.A |
| Public sharing of source/executable code based on the data | **Verified permission** (subject to third-party IP) | Rules §8.B |
| Transmit / publish / redistribute the Data | **Verified restriction** | Rules §7.B |
| Portfolio project as “academic research and education” | **Unresolved interpretation** | Owner decision required |
| Publishing aggregate metrics/figures | **Unresolved interpretation** | Not explicitly authorized; redistribution of Data forbidden |
| Overall license label for M0 | **`restricted`** | Data page + rules |

Artifact: `artifacts/m0/licensing_assessment.json`.

**Distinction:** verified rule text ≠ clearance for the intended public portfolio deliverable. Publication compatibility remains an owner gate.

---

## 3. Structural / monetary integrity

**Status:** `not_executed` (blocked on missing local files).

### What is known from documentation only

- Transaction grain: one row with fields `msno`, `payment_method_id`, `payment_plan_days`, `plan_list_price`, `actual_amount_paid`, `is_auto_renew`, `transaction_date`, `membership_expire_date`, `is_cancel`.
- Membership (`members_v3`): `msno`, `city`, `bd`, `gender`, `registered_via`, `registration_init_time`.
- Dates are daily (`%Y%m%d`); no time-of-day → **same-day ordering cannot be authoritative**.
- `members.csv` historically leaked future-looking `expiration_date` (competition discussion/history); `members_v3` removes it. Remaining membership fields are still **undated snapshots** for point-in-time feature safety except `registration_init_time` (plausibly historical).

### Provisional payment-candidate rule prepared for re-run (not validated on KKBox)

`actual_amount_paid > 0 AND is_cancel = 0`

This is a **provisional diagnostic convention**, not a claim that every such row is a distinct cash receipt. On re-run the audit will quantify:

- zero/negative amounts and cancel rows with positive amounts;
- exact duplicates within/across `transactions` / `transactions_v2`;
- same-day multi-transaction rates;
- list price vs amount paid mismatches;
- join multiplicity to members.

No monetary totals are reported here because fabricating empirical findings is forbidden.

---

## 4. Acquisition population comparisons

**Status:** `not_executed`.

Prepared comparison (to run after data access) under the provisional payment-candidate rule:

| Candidate | Definition |
|---|---|
| A | First observed qualifying paid subscription per customer |
| B | First observed paid subscription after a 90-day washout from the earliest observed transaction date |
| C (preferred if defensible) | First paid subscription for customers whose `registration_init_time` falls inside observed coverage and first pay occurs on/after registration |

**Methodological risk (design-level, not yet quantified):** first observed payment ≠ proven true acquisition. Washout reduces left-censoring risk but cannot prove new paid acquisition. If C is not defensible, the owner must approve an episode-based fallback and revised business language — not a silent substitution.

---

## 5. Lifecycle feasibility

**Status:** empirical reconstruction `not_executed`.  
**Status:** provisional logic unit-tested on **synthetic fixtures only**.

### Provisional rule set (non-authoritative)

- Grace period: 30 days after expiration (matches competition definition text).
- Effective churn date: expiration lacking in-grace renewal.
- Confirmation date: expiration + 30 days.
- Incomplete grace relative to observation end → `right_censored_grace`, not confirmed churn.
- Cancel ≠ churn; cancel may adjust expiration (per official examples).
- Reactivation: first payment-candidate after confirmation.
- Same-day order: sorted provisionally by `(transaction_date, expire, is_cancel, source_file, source_row)` — explicitly non-authoritative.

Implementation: `src/customer_intelligence/m0/lifecycle.py`  
Tests: `tests/test_lifecycle_provisional.py`

### Edge cases flagged for M1 (from documentation + synthetic checks)

- Advance / delayed renewals relative to expire.
- Cancel-then-renew plan changes within grace.
- Ambiguous same-day sequences.
- End-of-observation right censoring of grace.
- Payments after first confirmed churn (reactivation economics) — **not quantified** on KKBox yet.

No KKBox reactivation frequency or post-churn payment share is claimed.

---

## 6. Temporal evaluation feasibility

**Status:** `not_executed` empirically.

### Documented constraint sketch (hypothesis)

If observation is complete through **2017-03-31** as documented:

- A customer acquired on date `a` has mature 180-day payment labels only if `a + 180 ≤ 2017-03-31` ⇒ acquisitions on/before roughly **2016-10-02**.
- Landmark L=60 requires `a + 60 ≤ observation end` for feature/label alignment checks; both landmarks must share the evaluation population.
- First-churn ascertainment adds the 30-day grace: confirmation needs `expire + 30 ≤ observation end`.

### Concrete dated proposal

**Not issued.** A dated train/validation/held-out calendar would be speculative without measured cohort counts, mature-cohort counts, and verified observation end.

The audit runner includes `propose_temporal_split()` to emit a dated proposal automatically once maturity tables exist (`artifacts/m0/temporal_split_proposal.json` on successful re-run). Until then:

- Feasibility of the 180-day design: **unresolved**.
- Feasibility of the 90-day fallback: **unresolved**.
- Number of distinct mature cohorts: **unknown**.

---

## 7. Computational resources (M0.6)

**Status:** local environment measured; ingestion not measured (no raw files).

| Resource | Measurement |
|---|---|
| Platform | macOS-26.6.2-arm64 |
| Python | 3.11.14 (uv-managed) |
| CPU count | 10 |
| RAM | 16.0 GB |
| Disk free | ~233.5 GB |
| DuckDB | 2.0.1 |
| pandas | 3.1.1 |

Artifact: `artifacts/m0/resources.json`.

**Recommended M1 execution strategy (provisional):** full local DuckDB/Parquet processing appears plausible given free disk and 16 GB RAM, subject to measured file sizes after download. If peak memory becomes constraining, use deterministic customer-level sampling with full-history retention (implemented in the audit harness). No distributed/cloud compute proposed.

Public references commonly describe multi-GB compressed transaction/log archives; exact local sizes remain unmeasured here.

---

## 8. Recommended changes to provisional project-design parameters

| Parameter | Current provisional design | M0 recommendation |
|---|---|---|
| Dataset | KKBox transactions + members | **Retain as candidate**, pending access + empirical audit |
| Horizon 180 / landmarks 30–60 | Provisional | **No change yet** — evidence insufficient |
| Fallback horizon 90 | Allowed if 180 infeasible | Keep as contingent option; not activated |
| Churn definition | 30-day post-expire | Aligns with documented competition definition; still needs empirical edge-case audit |
| Economic target | Sum of recorded payments | Keep NTD recorded amounts as proxy; confirm duplicate/cancel treatment after data access |
| Population | Newly paid customers | Still provisional; prefer C if defensible after measurement |
| Publication | Public portfolio intended | **Owner must resolve** license interpretation before promising public aggregates |

No silent design changes were made.

---

## 9. Package execution status

| Package | Status | Notes |
|---|---|---|
| M0.1 Access, provenance, coverage | **Partial** | Rules/docs inventoried; local file metrics blocked |
| M0.2 Structural/monetary | **Not executed** | Needs local files |
| M0.3 Acquisition/cohorts | **Not executed** | Needs local files |
| M0.4 Lifecycle feasibility | **Logic only** | Synthetic unit tests; no KKBox traces |
| M0.5 Temporal evaluation | **Not executed** | No maturity table / dated split |
| M0.6 Computational | **Partial** | Host resources measured; ingest runtime unknown |

---

## 10. Reproduction, validation and artifacts

### Environment

```bash
uv sync --extra dev
```

### Audit entry point

```bash
uv run python scripts/run_m0_audit.py
```

Expected current result without data: recommendation `blocked`, exit code `2`.

### Tests / validations performed

```bash
uv run pytest -q
```

Result on 2026-11-26: **10 passed**.

Covered:

- Config loading and required-file inventory under missing data.
- End-to-end audit returns `blocked` with explicit missing-file list.
- Provisional lifecycle behaviors on synthetic fixtures: payment-candidate filtering, confirmed churn, in-grace renewal, reactivation after confirmation, right-censored grace, cancel-not-automatic-churn scenario, horizon payment sums.

**Not performed (blocked):** source row/customer count reconciliation on KKBox; join multiplicity on real members; coverage/maturity calculations on real cohorts; real lifecycle traces; sampling determinism on real customer IDs; date-boundary cases on observed KKBox histories.

### Artifacts created

| Path | Contents |
|---|---|
| `artifacts/m0/m0_run_summary.json` | Full run status / blocker |
| `artifacts/m0/file_inventory.json` | Required/optional file presence |
| `artifacts/m0/licensing_assessment.json` | Verified vs unresolved license points |
| `artifacts/m0/documented_source_semantics.json` | Documented schemas/coverage hypothesis |
| `artifacts/m0/resources.json` | Host resource measurements |
| `artifacts/m0/private/` | Reserved for customer-level traces (empty; git-ignored policy) |

Shareable report: this file. Raw competition data are not present and must not be committed.

### Owner unblock commands (after rule acceptance)

```bash
mkdir -p data/raw/kkbox
# Requires authenticated Kaggle CLI and accepted rules:
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions_v2.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f members_v3.csv.7z
# Extract archives into data/raw/kkbox/, then:
uv run python scripts/run_m0_audit.py
```

Do **not** download `user_logs` / `user_logs_v2` for V1.

---

## 11. Deviations from protocol

1. **Empirical M0.2–M0.5 not completed** — forced by access blocker; protocol allows stopping and documenting the blocker.
2. **No dated temporal evaluation proposal** — withheld rather than speculated without cohort maturity evidence.
3. **No KKBox-derived quantitative tables** — protocol forbids fabricating empirical findings or substituting synthetic data for unavailable KKBox evidence.
4. **Minimal repo only** — no dbt, no modeling libraries, no full target architecture scaffold (per protocol).
5. **Provisional lifecycle unit tests use synthetic fixtures** — allowed for logic checking; explicitly not used as feasibility evidence for KKBox.

---

## 12. Conclusion

M0 is **complete as a blocker report**: the smallest action to unblock is authorized Kaggle rule acceptance + download of the three required files, followed by re-running `scripts/run_m0_audit.py` and owner review of the resulting empirical artifacts.

Until that re-run and owner decisions on publication scope, the feasibility gate remains **not passed**, and M1 must not start.
