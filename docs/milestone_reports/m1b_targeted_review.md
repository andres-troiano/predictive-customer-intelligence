# M1.B — Targeted Lifecycle Correctness Review

**Status:** Corrections implemented; recommended for M1.B closure pending owner approval.  
**Preserves:** `docs/milestone_reports/m1b_report.md` (historical)  
**Artifacts:** `artifacts/m1b/` (regenerated aggregates)  
**Tests:** `tests/test_m1b_lifecycle.py` (30 lifecycle cases); full suite 39 passed

## 1. Root causes

### 1.1 L30 “reactivated” = 10,219 was a labeling error

Under inclusive 30-day grace, post-acquisition confirmation requires `effective_churn + 30`, so confirmation cannot fall at or before `acquisition + 30` for a first paid episode that starts at acquisition with a non-negative remaining term. Empirically, **0** Population C customers had acquisition-episode reactivation by L30.

The prior landmark walker iterated **historical** episodes. Customers with a pre-acquisition episode that had already confirmed and “reactivated” into the acquisition episode were labeled `reactivated` at L30. That count matched pre-acquisition structure:

| Quantity | N |
|---|---:|
| Pre-acquisition entitlement (corrected run) | 41,095 |
| Acquisition episode ≠ historical episode 1 | 10,981 |
| Prior false L30 reactivated | 10,219 |

**Root cause:** historical episode numbering used as if it were post-acquisition reactivation.

### 1.2 Fixed-horizon Section 4.2 was an unfair comparison

The original M1.B report compared **all** Population C frequencies to an **H180-mature** M0 sample. Corrected diagnostics use explicit mature denominators.

### 1.3 Cancel-only initiation

Cancel events could previously start episodes / count as reactivation. Corrected rule: only non-cancel entitlement-valid events may initiate or reactivate; cancels only adjust an open episode. Orphan cancels recorded: **8,835** events.

## 2. Targeted implementation changes

| Change | Detail |
|---|---|
| Acquisition-anchored outcomes | Churn/confirmation/reactivation and landmark states use `acquisition_episode_id` onward |
| `can_initiate_episode` | `entitlement_valid AND is_cancel = 0` |
| Cancel after grace | Confirms prior episode; does **not** reactivate |
| Shorter non-cancel expire | Still ignored via `max(...)`; flagged in quality |
| Expire = transaction date | Remains valid same-day entitlement (inclusive calendar dates) |
| Acquisition anchor unresolved | Flagged when paid acquisition entitlement cannot be established (not fabricated) |
| Diagnostics | H180-mature / H180+30-mature cohorts; expanded same-day sensitivity |

Architecture unchanged (dbt events + Python stateful engine).

## 3. Corrected acquisition-anchored semantics

| Quantity | N / result |
|---|---:|
| Population C | 661,238 |
| Pre-acquisition entitlement | 41,095 |
| Acquisition episode not historical #1 | 10,981 |
| Acquisition anchor unresolved | **1** |
| L30 reactivated (all Pop C) | **0** |
| L30 active / in_grace / beyond obs / unresolved | 624,943 / 13,106 / 23,188 / 1 |
| L60 reactivated (post-acquisition) | 577 |

Survival origins and post-acquisition outcomes now align with the paid-acquisition estimand. Historical episodes are retained but do not redefine Population C or landmark “reactivated” labels.

## 4. Corrected fixed-horizon and landmark diagnostics

Monetary boundary: inclusive `acq <= txn <= acq+180`. Observed frequencies only (no censoring-adjusted estimators).

| Cohort / estimand | N | Share |
|---|---:|---:|
| H180 monetary mature (`acq+180 ≤ 2017-03-31`) | 514,541 | — |
| H180+30 mature (`acq+210 ≤ obs end`) | 492,744 | — |
| First effective churn through **H150** among H180-mature | 137,825 | **26.8%** |
| First effective churn through **H180** among H180+30-mature | 142,138 | **28.8%** |
| Reactivation within H180 \| H150-confirmed (H180-mature) | 45,288 / 137,825 | **32.9%** |
| Post-effective / post-confirmation payment share of H180-mature totals | — | **3.55%** / **3.55%** |

Remaining-value (H180-mature):

| Landmark | Remaining NTD | Post-conf / remaining | First-ep active | Monthly-plan ∩ active |
|---|---:|---:|---:|---:|
| L30 | 214,095,574 | 6.00% | 502,957 | 431,945 |
| L60 | 168,093,046 | 7.62% | 436,878 | 368,017 |

### M0 sample cross-check (n=3,000 H180-mature)

Corrected engine on the existing targeted-review sample:

| Metric | Corrected on M0 sample | Prior M0 provisional |
|---|---:|---:|
| Churn through H150 / sample | 26.6% | 28.2% within H180 (related, not identical) |
| Reactivation within H180 \| confirmed | 32.6% | 28.8% |
| L30 reactivated | 0 | 0 |
| L30 active / in_grace | 2,938 / 62 | 2,712 / 283 |

Residual gaps vs provisional M0 reflect rule differences (acquisition anchoring, cancel initiation, expire validity, inclusive grace), not population mix alone.

## 5. Same-day sensitivity (primary vs `renew_before_cancel`)

Among 51,970 same-day multi-event customers:

| Effect | N | Share of same-day multi |
|---|---:|---:|
| Episode signature changed | 6,679 | 12.9% |
| Acquisition-anchored churn/confirmation date changed | 6,045 | 11.6% |
| L30 first-episode active eligibility changed | 3,819 | 7.3% |
| Monthly-plan structured eligibility changed | 3,696 | 7.1% |

H180-mature same-day subset (n=46,285): payment remaining totals are ordering-invariant; post-confirmation remaining shifts when confirmation dates move (L30 primary 1.18M NTD vs alt 1.50M NTD).

## 6. Lifecycle quality and ascertainment

| Concept | Finding |
|---|---|
| Fully unresolved customers (full history) | **1** (`unresolved_acquisition_anchor`) |
| Customers with ignored invalid-expire events | 19,543 |
| Pop C subscription events with invalid expire | 22,094 / 5,886,347 (all `expire < txn`) |
| Events with expire after 2030-12-31 in Pop C | **0** |
| Expire = transaction date (customers) | 67,747 |
| Shorter non-cancel expire ignored (customers) | 445 |
| Prior “1 unresolved at L30” vs “0 unresolved” | Now aligned: the single unresolved customer is the acquisition-anchor failure; L30 unresolved = 1 |

Deterministic resolution ≠ semantic certainty for same-day order and shorter non-cancel expires. Full-history quality / ordering-sensitivity flags must not be used as historical predictive features.

## 7. Tests and reconciliation

- Added/extended synthetic tests: pre-acquisition free → paid acquisition; acquisition not episode 1; acquisition-anchored reactivation; cancel-only after churn; cancel during grace; zero-payment reactivation; expire=txn; shorter non-cancel; unreliable acquisition entitlement; prefix invariance.
- M1.A invariants verified on rerun: Population C 661,238; payments 3,368,800,029 NTD; deduped rows 22,975,416.
- Denominators in `artifacts/m1b/fixed_horizon_diagnostics.json` reconcile with stated cohort definitions.

## 8. Remaining limitations

1. Same-day order remains a policy, not chronology (~1% of Pop C episode-sensitive).
2. Non-cancel shorter expires do not shorten entitlement (`max` rule).
3. Upper expire bound 2030-12-31 is precautionary (no Pop C hits); lower bound / expire-before-txn drives invalid flags.
4. H180 payment maturity ≠ H180+30 churn ascertainment for late acquisitions.
5. One unresolved acquisition anchor requires exclusion or special handling in M1.C risk sets.

## 9. Recommendation

**Approve M1.B closure** for progression to M1.C, contingent on owner acceptance of:

- acquisition-anchored landmark/churn semantics,
- cancel-only non-initiation,
- H180-mature diagnostic denominators,
- retained primary same-day policy `cancel_before_renew`.

Do not begin M1.C until owner approval.
