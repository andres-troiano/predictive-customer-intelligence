# M2 — Cohort & Retention Intelligence

**Status:** Complete; awaiting owner review before M3.  
**Depends on:** Approved M1 closure (single-grace ascertainment; inclusive-active risk sets).  
**Config:** `configs/m2.json`  
**Protocol:** `docs/evaluation_protocol.md` (unchanged)  
**Artifacts:** `artifacts/m2/` (aggregates and figures)  
**Customer-level outputs:** local interim only (`data/interim/m2/`); unpublished

## 1. Scope and population

Descriptive and nonparametric analysis of acquisition, retention, renewal timing, reactivation economics, and a minimal historical monetary baseline. Evidence is intended to inform M3/M4 model choices—not to exhaustively explore features or train covariate models.

| Item | Choice |
|---|---|
| Analysis population | Development only: **initial_train ∪ validation** (N = **115,339**) |
| Partitions kept explicit | initial_train **51,418**; validation **63,921** |
| Held-out | Excluded from all development analysis and baseline scoring |
| Observation / ascertainment | Admin end **2017-03-31**; confirmed event iff `confirmation_date ≤ C` (grace once) |
| Reused inputs | M1.A payments; M1.B lifecycle / entitlements; M1.C landmarks (closure-corrected) |

Frozen experimental partitions were not modified. No Cox, discrete-time hazard, or direct CLV models were fit. Held-out outcomes were not inspected for modeling decisions.

## 2. Cohort patterns

### 2.1 Acquisition and initial billing

Monthly acquisition volumes differ by construction of the calendar windows (Jan–Apr 2015 train; Nov–Dec 2015 validation). Initial plan composition differs sharply:

| Partition | Share plan_days=30 | Share plan_days=31 | Share other | Mean first payment (NTD) |
|---|---:|---:|---:|---:|
| initial_train | 60.9% | 16.8% | 21.5% | 332.2 |
| validation | 90.1% | 0.0% | 9.4% | 221.6 |

Validation is dominated by 30-day plans and lower first-payment amounts. This is a descriptive composition difference, not a causal claim.

### 2.2 Active entitlement and cumulative payments by age

Using original monthly cohort denominators (including later churned / reactivated members) and age grid `{0,30,60,90,120,150,180}`:

- Observable active-entitlement share declines with age; validation remains somewhat higher at later ages (partition-averaged active share at day 180 ≈ **0.72** train vs **0.77** validation).
- Mean cumulative recorded eligible payments per original member rise with age; train means remain higher (≈ **827** NTD at day 180 vs ≈ **684** validation), consistent with higher initial ticket size.
- Incomplete follow-up is not coerced to zero: means use complete-follow-up denominators only. All development cohorts are H180-complete under the admin observation end.

Figures: `artifacts/m2/figures/acquisition_volumes.png`, `entitlement_and_payments_by_age.png`.

### 2.3 Structured-comparator eligibility (train vs validation)

Inclusive-active survival risk-set rates are high in both partitions. Structured eligibility (risk set ∩ unambiguous observable 30-day plan) diverges:

| Landmark | Partition | Survival risk rate | Structured rate (of partition) | Plan-30 share of risk | Expire=landmark share of risk |
|---|---|---:|---:|---:|---:|
| L30 | train | 97.7% | 56.2% | 57.5% | 29.3% |
| L30 | validation | 98.5% | 88.5% | 89.8% | 19.8% |
| L60 | train | 83.6% | 39.1% | 46.8% | 12.1% |
| L60 | validation | 86.4% | 75.4% | 87.3% | 5.7% |

Within each risk set, structured eligibility coincides with unambiguous plan_days=30 (by construction). The large train–validation gap in structured coverage is therefore the descriptive counterpart of the initial plan-mix difference above, with a secondary correlate in expire-equals-landmark frequency (higher in train, especially at L30). These are composition diagnostics for M4 comparator denominators, not causal explanations.

## 3. First-churn survival vs active entitlement

### 3.1 Concepts kept separate

| Concept | Meaning in M2 |
|---|---|
| Active entitlement | Contemporaneous service coverage from entitlement intervals / landmark state |
| First-churn KM survival | Right-censored time-to-first-**effective** churn |
| Confirmed-churn status | Ascertained after grace; used for labeling, not equated with KM survival |

Kaplan–Meier estimates are **not** probabilities of currently having active service.

### 3.2 Acquisition-anchored KM (H150)

Single-grace ascertainment under C = 2017-03-31. One unresolved-anchor customer excluded from the KM risk set.

| Population | N | Events | Ŝ(150) |
|---|---:|---:|---:|
| initial_train | 51,417 | 15,506 | 0.698 |
| validation | 63,921 | 18,146 | 0.716 |
| development pooled | 115,338 | 33,652 | **0.708** |

### 3.3 Landmark-conditional KM (inclusive-active risk sets)

Calendar residual duration is used directly, **including duration 0** when effective churn falls on the landmark (no invented timestamps; no dropping of boundary events). Reported horizons are residual calendar days to H150 (120 at L30; 90 at L60).

| Landmark | N risk (dev) | Events | Zero-calendar-duration events | Ŝ(residual H150) pooled |
|---|---:|---:|---:|---:|
| L30 | 113,183 | 31,594 | 9,260 | 0.721 at u=120 |
| L60 | 98,232 | 16,697 | 1,573 | 0.830 at u=90 |

These risk-set and zero-duration counts match the M1 closure development diagnostics.

Pointwise Greenwood intervals are stored with the curves in `artifacts/m2/survival_analysis.json`. Figures: `km_acquisition_anchored.png`, `km_landmark_conditional.png`.

### 3.4 Empirical timing of churn risk

Acquisition-anchored event times among confirmed events:

- Quartiles: **30 / 59 / 90** days
- Share on days 0–30: **33.3%**; days 31–60: **21.4%**
- Share exactly on a multiple of 30: **37.0%**

Empirical hazards spike at billing-aligned intervals (notably acquisition days 30–45: hazard ≈ **0.126**) and at landmark residual day 0 for L30 (hazard ≈ **0.082**, reflecting expire-on-landmark mass). Figure: `empirical_hazard_acquisition.png`.

**Implication for M3:** billing-aligned event mass and valid zero-calendar-duration landmark events favor discrete-time or inclusive-day encodings that preserve boundary events. A Cox model remains a candidate on an appropriately encoded continuous/day scale, but proportional-hazards and smooth-baseline assumptions should be checked against this cycle structure. M2 does not fit either model.

## 4. Reactivation and monetization

Mature development cohorts (all 115,339 are H180-mature):

| Denominator | N | Observed within-H180 reactivation |
|---|---:|---:|
| H150-confirmed first churn | 33,653 | **11,084 (32.9%)** |

This is an observed frequency under a fixed horizon, not a censoring-adjusted probability.

Remaining H180 payments by observable landmark state (development, matches M1.C development decomposition):

| State | L30 N | L30 remaining NTD | L60 N | L60 remaining NTD |
|---|---:|---:|---:|---:|
| active | 113,183 | 47,005,574 | 98,232 | 35,754,625 |
| in_grace | 2,155 | 325,263 | 15,176 | 1,779,106 |
| confirmed_churned | 0 | 0 | 1,760 | 147,772 |
| reactivated | 0 | 0 | 170 | 43,016 |

Post-first-churn / post-confirmation shares of **remaining** payments (retrospective; identical post-eff and post-conf shares in these windows):

| Landmark | Population | N | Share of remaining after effective churn |
|---|---|---:|---:|
| L30 | full monetary | 115,339 | 6.5% |
| L30 | structured comparator | 85,452 | 6.5% |
| L60 | full monetary | 115,339 | 8.0% |
| L60 | structured comparator | 68,319 | 3.4% |

Subsequent plan / list-price changes after the landmark within the structured comparator (still retrospective diagnostics, not features):

| Landmark | Share plan change | Share price change |
|---|---:|---:|
| L30 | 16.6% | 20.6% |
| L60 | 11.6% | 15.7% |

**Implication for structured CLV (M4):** a non-trivial fraction of remaining value arrives after first effective churn / confirmation, and plan/price changes are common enough that a constant-price first-episode renewal approximation omits measurable value—especially if reactivation (~33% among confirmed churners) is ignored. Structured CLV should remain a bounded comparator with explicit omission diagnostics, not a claim to total customer value.

## 5. Historical monetary baseline

Minimal reproducible historical-mean baseline for remaining recorded eligible payments:

- **Fit:** initial_train rows with `monetary_label_available_at_initial_fit` (cutoff 2015-11-01)
- **Score:** validation only (held-out not scored)
- Separate means for full monetary population and structured-comparator subset

| Landmark | Train mean (full / structured) NTD | Val N (full / structured) | Val MAE full | Val MAE structured | Val signed mean error full |
|---|---:|---:|---:|---:|---:|
| L30 | 420.8 / 482.3 | 63,921 / 56,571 | 198.1 | 181.6 | +18.8 |
| L60 | 323.0 / 453.5 | 63,921 / 48,208 | 184.5 | 143.7 | −7.4 |

Aggregate relative error on validation totals is small at L30 (~+4.7% full) and modest at L60. This baseline is a reusable M4 reference only—not a final model comparison.

## 6. Evidence for M3 / M4

Supported by this analysis:

1. **Retention is incomplete by H150** (pooled Ŝ ≈ 0.71 from acquisition); landmark-conditional survival is higher among those still inclusive-active, as expected.
2. **Churn timing is billing-aligned**, with material mass at 30-day multiples and landmark boundary (duration 0) events → encoding choice matters before Cox vs discrete hazard.
3. **Train vs validation structured eligibility differs mainly with plan mix** (and expire-boundary frequency)—comparator denominators will not be exchangeable across partitions without conditioning on observable plan composition.
4. **Reactivation (~33%) and post-churn remaining payments (≈3–8% of remaining)** limit how much a no-reactivation structured renewal model can recover of total remaining value.
5. **Historical means are a weak but honest reference**; individual MAE remains large relative to mean remaining value.

## 7. Assumptions and limitations

- Administrative observation end used for development descriptive KM; fit-date-aware survival label availability is deferred to M3 training protocol.
- Entitlement-by-age uses M1.B entitlement intervals; landmark state uses M1.C prefix replay—aligned contracts, different grains.
- Observed reactivation frequencies are not IPCW / censoring-adjusted.
- No covariate adjustment; no causal interpretation of partition differences.
- Aggregate artifacts may be publication candidates after owner content review; customer-level data remain local.

## 8. Validation and reproduction

```bash
uv sync --extra dev
# Prerequisites (validated M1 outputs must already exist):
uv run python scripts/run_m1a.py
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py

uv run python scripts/run_m2.py
uv run pytest -q
```

**Tests:** 80 passed (7 M2 unit cases covering zero-duration KM, hazard bins, baseline errors, held-out exclusion contract, and incomplete-follow-up reporting semantics).

**Primary aggregates:** `artifacts/m2/cohort_analysis.json`, `survival_analysis.json`, `reactivation_monetization.json`, `historical_baseline.json`, `m2_run_summary.json`.

## 9. Recommendation

**Close M2 after owner review.** Proceed to M3 with: H150 first-effective-churn estimand; inclusive-active landmark risk sets; explicit time encoding for zero-duration events; and billing-cycle diagnostics as assumption checks for Cox vs discrete-time hazard. Keep the historical-mean baseline unchanged for M4 comparison.
