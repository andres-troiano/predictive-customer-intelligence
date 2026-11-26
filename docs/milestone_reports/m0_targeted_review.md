# M0 Targeted Feasibility Review

**Project:** Predictive Customer Intelligence  
**Date (UTC):** 2026-11-26  
**Parent report (historical):** `docs/milestone_reports/m0_report.md`  
**Revised recommendation:** `conditional go`

This review answers the owner’s post-M0 questions. It does not replace the historical M0 report; it corrects the temporal protocol and clarifies reactivation, billing, monetary, and ascertainment findings.

Supporting artifacts: `artifacts/m0/targeted_review/`.

---

## 1. Corrected temporal evaluation protocol

### 1.1 Why Section 6.2 was invalid

Automated checks reject the prior Section 6.2 pattern (`tests/test_temporal_protocol.py`):

| Failure | Prior pattern |
|---|---|
| Validation/test acquisition overlap | Validation window extended into the held-out acq range |
| Validation labels before selection | Selection `2016-09-01` before validation H180 maturity for late validation acqs |
| Complete test follow-up (month-level) | Partial October treated as a full held-out cohort |

Prefer **one valid held-out evaluation** over multiple invalid chronological folds.

### 1.2 Recommended H180 protocol (Population C)

Boundary convention (explicit):

- Acquisition windows are **inclusive** of start and end calendar dates.
- Monthly cohort = calendar month of `acq_date`.
- Payment label maturity for a customer: `acq_date + 180 <= observation_end`.
- Latest cohort-level payment maturity uses **month-end(acq_month) + 180**.
- Landmark prediction date: `acq_date + L` (L ∈ {30, 60}).
- Observation end (primary): **2017-03-31**.
- Churn confirmation delay: **+30 days after effective expiration**; incomplete grace ⇒ right-censor for survival (not automatic non-event).

| Stage | Specification |
|---|---|
| Initial training acquisition window | **2015-01-01 → 2015-04-30** (Jan–Apr 2015) |
| Training label availability (latest) | **2015-10-27** (30 Apr + 180) |
| Initial model fitting date | **2015-11-01** |
| Validation acquisition window | **2015-11-01 → 2015-12-31** (Nov–Dec 2015) |
| Validation prediction window | landmarks `acq+30` / `acq+60` (earliest L30: **2015-12-01**) |
| Validation label availability (latest) | **2016-06-28** (31 Dec 2015 + 180) |
| Model selection date | **2016-07-01** |
| Final refitting date | **2016-07-01** |
| Final refit eligible training population | **train ∪ validation only** (not intervening buffers) |
| Held-out test acquisition window | **2016-07-01 → 2016-09-30** (Jul–Sep 2016) |
| Held-out prediction window | L30 from **2016-07-31**; L60 from **2016-08-30** (all ≥ final fit/selection) |
| Test label availability (latest) | **2017-03-29** (30 Sep 2016 + 180) |

Unused chronological buffers (not in train/val/test): May–Oct 2015; Jan–Jun 2016. They may be used later only with a new, separately validated protocol.

### 1.3 Population C partition sizes

| Partition | Customers | Monthly cohorts | All H180-mature? |
|---|---:|---:|---|
| Initial training (Jan–Apr 2015) | 51,418 | 4 | Yes |
| Validation (Nov–Dec 2015) | 63,921 | 2 | Yes |
| Final refit (train ∪ validation) | 115,339 | 6 | Yes |
| Held-out test (Jul–Sep 2016) | **80,799** | **3** | Yes |

Held-out monthly counts: Jul 2016 **31,090**; Aug **27,995**; Sep **21,714**.

### 1.4 Validation checklist (candidate protocol)

All hard checks **pass**:

- No customer/window overlap among train, validation, test  
- Training labels available at initial fit  
- Validation labels available before selection  
- Train∪validation labels available at final refit  
- All held-out L30/L60 prediction dates ≥ final fit/selection  
- Complete held-out payment follow-up by 2017-03-31  
- Identical L30/L60 evaluation customers feasible on the same test window  
- Multiple complete held-out months (3)

### 1.5 Survival vs payment maturity

Payment maturity ≠ churn ascertainment.

For Jul–Sep 2016 test cohorts, latest `month_end + 180 + 30` = **2017-04-28** > observation end. Therefore **not all** held-out customers have complete H180+grace churn confirmation by 2017-03-31. Survival training/evaluation must right-censor incomplete grace; do not treat payment-mature customers as fully ascertained for first churn through the horizon.

### 1.6 March 2017 sensitivity

| Scenario | Obs end | Test window | Held-out n | Protocol |
|---|---|---|---:|---|
| Include March 2017 (preferred) | 2017-03-31 | Jul–Sep 2016 | 80,799 | Pass |
| Exclude March 2017 | 2017-02-28 | Jul–Aug 2016 only | 59,085 | Pass (2 months) |

Excluding March remains feasible but drops September and ~26% of held-out customers. Prefer including March unless owner judges final-month coverage untrustworthy.

Artifacts: `artifacts/m0/targeted_review/temporal_protocol.json`.

---

## 2. Reactivation economics (clarified)

Sample: deterministic H180-mature Population C lifecycle sample, **n = 3,000**, seed 42, observation end 2017-03-31. Provisional 30-day grace. Estimates are **observed frequencies**, not censoring-adjusted probabilities.

### 2.1 What the earlier 42.6% / 3.4% meant

| Prior headline | Clarified meaning |
|---|---|
| ~42.6% reactivation | Among **all** provisionally `confirmed_churn` in the sample (n=1,341), share with any reactivation date in available history (often after day 180) |
| ~3.4% post-confirmation payments | Share of **total** sample H180 payment-candidate amount with `transaction_date > confirmation_date` |

Those denominators mixed horizons. Corrected fixed-horizon figures below.

### 2.2 Fixed-horizon (H180) diagnostics

| Quantity | Definition | Result |
|---|---|---:|
| Confirmed first churn within H180 | `effective_churn_date ≤ origin+180` and confirmed | **846 / 3000 = 28.2%** |
| Reactivation within H180 \| confirmed within H180 | `reactivation_date ≤ origin+180` | **244 / 846 = 28.8%** |
| Reactivation any available follow-up \| confirmed within H180 | reactivation after confirmation, still ≤ obs end | **375 / 846 = 44.3%** |
| Post-**effective**-churn payments / total H180 | amount after effective churn date | **3.41%** |
| Post-**confirmation** payments / total H180 | amount after confirmation date | **3.40%** |

Unrestricted follow-up reactivation (44.3%) exceeds within-H180 reactivation (28.8%) because many returns occur after day 180 but before observation end. Neither is a Kaplan–Meier / censoring-adjusted probability.

### 2.3 Remaining-value targets at landmarks (retrospective)

Post-confirmation H180 amount as a fraction of **remaining** H180 payment-candidate after L30/L60:

| Metric | L30 | L60 |
|---|---:|---:|
| Aggregate post-confirmation / aggregate remaining | **5.7%** | **7.2%** |
| Mean customer-level fraction (where remaining > 0) | 8.4% | 10.0% |

These are **retrospective outcome decompositions**. At prediction time the model does not know future confirmation/reactivation; landmark state is mostly still active:

| State at landmark (provisional) | L30 | L60 |
|---|---:|---:|
| Active / not yet expired | 2,712 | 2,535 |
| In grace, unascertained | 283 | 177 |
| Confirmed churned | 5 | 286 |
| Reactivated | 0 | 2 |

### 2.4 First-episode structured approximation

- Behavioral reactivation within H180 among early churners is common (**~29%**).  
- Economic share of total H180 payments after confirmation is modest (**~3.4%**; ~6–7% of remaining value at landmarks).

**Assessment:** A first-episode structured payment model can be a **defensible approximation to total H180 payments only if the omitted ~3% component is disclosed**. It is **not** a defensible description of retention dynamics. Primary monetary model for the total-payment estimand should remain **direct remaining-payment regression**; structured first-episode comparison is optional and must not be presented as full customer value without the disclosure.

Artifact: `artifacts/m0/targeted_review/reactivation_and_ascertainment.json`.

---

## 3. Plan and billing characteristics (Population C)

### 3.1 Duration structure

Payment-event vs customer-weighted views differ; both matter.

**First-plan customers (n = 661,238):**

| First `payment_plan_days` group | Customers | Share |
|---|---:|---:|
| 30 | 568,446 | **86.0%** |
| 180–365 | 28,463 | 4.3% |
| >365 | 24,815 | 3.8% |
| 90–179 | 17,302 | 2.6% |
| 0 (zero-duration) | 9,423 | 1.4% |
| Other short/odd | remainder | <3% |

**Payment events (n = 5,654,225):** 30-day plans are **~96%** of events and **~79%** of payment-candidate amount (NTD). Longer plans are fewer events but higher amount per event.

Zero-duration plan events: **36,347** (0.64% of events). Uncommon plan-day codes (outside a short allowlist): **39,777** events.

### 3.2 Within-customer change and renewal regularity

| Metric | Value |
|---|---:|
| Customers with ≥2 payment-candidate events | 549,654 (83.1%) |
| With ≥2 distinct plan durations | 85,187 (**12.9%**) |
| With ≥2 distinct list prices | 134,947 (**20.4%**) |
| Median gap between successive payments | **31 days** |
| After a 30-day plan: share of gaps in 25–40 days | **94.0%** |

Billing is **predominantly monthly and regular**, but not exclusively: prepaid/long plans and within-customer plan/price changes are material minorities.

### 3.3 Implication for structured monetization

A simple constant-price monthly renewal × survival model matches the **majority** regime (30-day auto-renew-like cycles) but is incomplete for:

- multi-month / annual prepay,  
- zero/odd durations,  
- plan and price changes (~13–20% of customers).

**Recommendation:** treat a simple renewal-based structured model as an optional, majority-regime comparator; keep a **flexible direct payment model** as the primary total-value estimator.

Artifact: `artifacts/m0/targeted_review/plan_billing_population_c.json`.

---

## 4. Reconciled monetary integrity

### 4.1 Dedupe inconsistency resolved

| Quantity | Value |
|---|---:|
| Exact payloads present in **both** files | **0** |
| Within-file exact duplicate groups | 3,222 |
| Payment-candidate sum (raw) | 3,369,071,981 |
| After within-file exact dedupe | 3,368,800,029 (−271,952) |
| After global payload dedupe (no `source_file`) | 3,368,800,029 (same) |

**Conclusion:** The earlier “cross-file dedupe” monetary reduction was a **mislabel**. The SQL grouped without `source_file`, so it removed **within-file** exact duplicates. Across-file exact overlap remains zero. Keep both files via `UNION ALL`; dedupe exact payloads **within file only**.

### 4.2 Positive-amount cancellations

| Metric | Value |
|---|---:|
| Cancel rows | 891,984 |
| Cancel with amount > 0 | 645,221 |
| Sum of those amounts | 93,002,240 NTD |
| Share with a prior/same-day matching non-cancel payment amount | **95.6%** |
| Share with same-day matching payment amount | 5.6% |

Evidence supports treating positive cancel amounts as **linked to existing payment/plan-change bookkeeping**, not additive cash receipts. This is still not verified cash-receipt semantics.

### 4.3 Recommended M1 payment contract (bounded)

1. **Payment candidate:** `actual_amount_paid > 0 AND is_cancel = 0`.  
2. **Exact dedupe:** within `source_file` only; no across-file exact-overlap assumption.  
3. **Cancels:** exclude from payment sums; retain for entitlement/expiration adjustments.  
4. **Same-day distinct payloads:** keep separate for payment sums; use an explicit provisional order only for entitlement reconstruction.  
5. Do not claim recognized revenue or cash verification.

Artifact: `artifacts/m0/targeted_review/monetary_reconciliation.json`.

---

## 5. Lifecycle ascertainment clarification

Prior report’s **1,378** “right-censored grace / still unascertainable” (and the current sample’s **1,659** coarse `right_censored_grace`) is a **coarse bucket**, not homogeneous.

Fine split of the current n=3,000 sample:

| Fine status | n | Meaning |
|---|---:|---|
| `active_entitlement_beyond_obs_end` | **1,602** | Last entitlement expire after observation end; administratively censored while apparently active |
| `confirmed_churn` | 1,341 | Confirmed under provisional rules |
| `incomplete_grace_at_obs_end` | **55** | Expire ≤ obs end but confirmation > obs end |
| `unresolved_invalid_expire` | **2** | Extreme/invalid expire markers during reconstruction |

### Landmark / survival implications

- **Landmark monetary evaluation:** retain all eligible original cohort members, including those who later churn or remain active; do not drop administrative actives.  
- **Survival / first-churn risk set:**  
  - active beyond obs end → right-censor at administrative end;  
  - incomplete grace → right-censor (do not label confirmed churn);  
  - invalid expire → exclude or quarantine under explicit data-quality rules;  
  - confirmed churn → event at effective date, with confirmation delay respected so no retrospective leakage into pre-confirmation features.  
- Payment-label maturity does **not** imply these survival cases are resolved.

Do not promote the provisional reconstruction to the final M1 implementation without freezing these contracts.

---

## 6. Recommended M1 decisions (for owner approval)

| Topic | Recommendation |
|---|---|
| Temporal protocol | Adopt §1.2 H180 calendar-cutoff protocol; keep March 2017 unless coverage is rejected |
| Population | Population C (already approved), with acquisition-limitation disclosure |
| Primary monetary model | Direct remaining-payment regression to H180 total under payment contract §4.3 |
| Structured comparator | Optional first-episode / monthly-renewal model; disclose omitted ~3% post-confirmation H180 amount; do not expand to multi-state |
| Survival | Separate estimand with grace censoring; do not equate to payment maturity |
| Membership features | `registration_init_time` only among members fields for PIT use |
| Publication | Still owner-gated under competition rules |

---

## 7. Remaining limitations

- Portfolio/aggregate publication interpretation unresolved.  
- Population C ≠ proven true acquisition.  
- Same-day order unknowable.  
- Lifecycle rules remain provisional.  
- Reactivation metrics are sample observed frequencies, not population or censoring-adjusted probabilities.  
- Final-month (March 2017) completeness not independently certified.  
- Simple structured renewal model ignores material long-plan and plan-change minorities.

---

## 8. Revised feasibility recommendation

**`conditional go`**

Empirical blockers in the prior temporal proposal are resolved by the corrected protocol, which passes automated rejection tests. KKBox + Population C + H180/L30/L60 remain feasible under local DuckDB.

Conditions before closing M0 / starting M1:

1. Approve the corrected temporal protocol in §1.2 (including March 2017 choice).  
2. Approve the bounded payment contract in §4.3.  
3. Approve the modeling stance on reactivation / structured CLV in §2.4 and §3.3.  
4. Confirm publication constraints for any shared aggregates.  

No model training, dbt, or M1 implementation was performed. Previous `m0_report.md` retained as historical evidence.

### Reproduction

```bash
uv sync --extra dev
uv run pytest -q
uv run python scripts/run_m0_targeted_review.py
```
