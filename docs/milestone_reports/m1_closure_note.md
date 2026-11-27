# M1 Closure Note — Survival Boundary Corrections

**Status:** Corrections implemented and validated; recommend M1 closure.  
**Preserves:** `docs/milestone_reports/m1c_report.md` (historical)  
**Updates:** `docs/evaluation_protocol.md`; landmark survival construction; `artifacts/m1c/` aggregates  
**Scope:** Bounded survival-boundary fix only (no lifecycle redesign, no modeling, no M2)

## 1. Ascertainment: documentation issue **and** implementation defect

Prior M1.C wording and code both treated `C − 30` as the **confirmation** deadline. That applies the 30-day grace twice.

| Quantity | Correct contract |
|---|---|
| `observation_cutoff` `C` | Last date outcomes may be observed (admin: 2017-03-31; or fit/selection date when simulating as-of knowledge) |
| `effective_event_cutoff` | `C − 30` |
| Confirmed event ascertainable | `confirmation_date <= C`, equivalently `E <= C − 30` |

**Impact on labels:** Yes — not documentation-only. Requiring `confirmation_date <= C − 30` omitted ascertainable events with confirmation in `(C − 30, C]`. After correction, **5,329** L30 and **2,620** L60 confirmed events have confirmation in that window (admin materialization).

Fit/selection/refit/held-out use the same rule with the relevant observation cutoff substituted for `C`. Conservative effective-date censoring for unconfirmed residual events and hard unresolved-outcome handling are preserved.

## 2. Inclusive-active landmark eligibility

Primary survival risk set now requires observable first-acquisition-episode **active** entitlement with expiration **on or after** the landmark (plus reliable acquisition anchor). Grace, confirmed-churned, reactivated, and unresolved states remain excluded.

| Landmark | Prior risk set (expire > T) | Corrected (expire ≥ T) | Expire-equals-landmark now included | Structured comparator |
|---|---:|---:|---:|---:|
| L30 | 484,769 | **624,943** | 140,174 | **527,521** (was 393,278) |
| L60 | 487,455 | **519,975** | 32,520 | **429,285** (was 400,218) |

Risk set equals the acquisition-anchored `active` landmark state counts from corrected M1.B.

### Zero calendar-duration events

Effective churn on the landmark yields `observed_residual_duration_days = 0` without altering the effective date. Counts:

| Scope | L30 | L60 | Total |
|---|---:|---:|---:|
| All Population C | — | — | 54,257 |
| Development (train ∪ validation) | 9,260 | 1,573 | **10,833** |

M3 must apply a consistent model-specific time encoding (e.g. inclusive day index or initial discrete hazard interval) to events, censoring, and horizons.

## 3. Corrected eligibility by partition

| Partition | L30 survival | L30 structured | L60 survival | L60 structured |
|---|---:|---:|---:|---:|
| Initial train | 50,210 | 28,881 | 43,008 | 20,111 |
| Validation | 62,973 | 56,571 | 55,224 | 48,208 |
| Held-out | 79,506 | 69,565 | 71,523 | 62,081 |
| Outside primary | 432,254 | 372,504 | 350,220 | 298,885 |

## 4. Development survival ascertainment / censoring

Among development risk-set members (train ∪ validation):

| Landmark | Risk set | Confirmed events | Censored event-free | Unconfirmed / excluded / unresolved |
|---|---:|---:|---:|---:|
| L30 | 113,183 | 31,594 | 81,589 | 0 |
| L60 | 98,232 | 16,697 | 81,535 | 0 |

## 5. Invariants and regression

| Check | Result |
|---|---|
| Population C | 661,238 |
| H180-mature monetary customers (identical L30/L60) | 514,541 |
| Remaining NTD L30 / L60 | 214,095,574 / 168,093,046 |
| Monetary reconciliation failures | 0 |
| Negative survival durations | 0 |
| Partition customer overlap | 0 |
| L30 reactivated | 0 |
| Pytest | **73 passed** (22 landmark cases including new ascertainment / inclusive-active tests) |

Lifecycle reconstruction, monetary targets, acquisition calendar, and held-out reservation are unchanged. Held-out outcomes were not used for decisions.

## 6. Protocol

`docs/evaluation_protocol.md` now states the single-grace ascertainment rule, inclusive-active eligibility, calendar vs model time encoding, full Population C definition, H150 primary survival / H180 monetary horizons, and that structured CLV through H180 is deferred to M3/M4.

## 7. Reproduction

```bash
uv run python scripts/run_m1c.py
uv run pytest -q
```

## 8. Recommendation

**Close M1.** Architecture, monetary datasets, features, partitions, and these survival-boundary corrections are ready for M2 pending owner approval.
