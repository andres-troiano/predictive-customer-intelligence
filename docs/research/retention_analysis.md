# Customer Retention, Renewal Timing and Reactivation

How long do newly acquired KKBox subscribers remain in their first subscription episode, when does first effective churn concentrate, and how much recorded payment activity continues after that event? This chapter summarizes descriptive evidence from the development acquisition cohorts. It motivates the landmark-conditional survival models in [Predicting Subscription Churn with Discrete-Time Survival Models](survival_results.md) and the restricted-horizon monetary analysis in [Early Customer Value Prediction](customer_value_results.md). Population, lifecycle, and evaluation definitions are fixed in the [methodology chapters](../methodology/data_and_population.md).

**Main findings.** Among development acquisitions, about 71% remain free of confirmed first effective churn through acquisition age 150. Churn risk concentrates near 30-day billing boundaries. Roughly one-third of customers with H150-confirmed first churn reactivate within H180. A non-trivial share of remaining recorded payments arrives after first effective churn. Training and validation cohorts differ sharply in initial plan mix and first-payment amounts—composition differences that matter for later model comparison.

## 1. Research questions

1. How do acquisition volumes and initial plan composition differ across the chronological development windows?
2. How does acquisition-anchored first-churn survival evolve through H150, and how does that differ from contemporaneous active entitlement?
3. Where does first effective churn concentrate in calendar time?
4. How common is reactivation after confirmed first churn, and how much remaining recorded payment activity arrives after that event?
5. What do these patterns imply for landmark-based survival prediction and subsequent monetary modeling?

## 2. Analytical population and observation windows

All results in this chapter use **development acquisitions only**: initial training (acquisition dates 2015-01-01 – 2015-04-30; $N=51{,}418$) and validation (2015-11-01 – 2015-12-31; $N=63{,}921$), totaling **115,339** customers from the registration-aligned paid-acquisition population. The held-out partition is excluded.

Descriptive Kaplan–Meier curves use the administrative observation end **2017-03-31** with single-grace ascertainment (`confirmation_date` $\le C_{\mathrm{obs}}$). All development cohorts are H180-mature under that observation end. This chapter is **descriptive**, not predictive: it does not fit covariate survival models and does not use held-out outcomes.

**Denominator note.** One development customer has an unresolved acquisition-anchor history. Acquisition-anchored KM therefore uses $N=115{,}338$ (that customer excluded) and counts **33,652** confirmed events. Monetary and reactivation tables that retain the full development population use $N=115{,}339$; the H150-confirmed-churn reactivation denominator is **33,653** because that unresolved customer is counted as confirmed churn in the reactivation query while being excluded from KM. Landmark-state tables below include an unresolved row so that state counts sum to 115,339.

## 3. Acquisition cohorts and customer composition

Monthly acquisition volumes differ by construction of the calendar windows. Initial billing composition differs sharply between partitions. Shares are computed over each partition’s customer count. “Other known plan” aggregates unambiguous `plan_days` values other than 30 or 31. “Ambiguous / unclassified” is the share with missing initial plan length on an ambiguous first-payment day (`share_first_day_ambiguous`); those rows are not included in the “other known” share under the SQL summary rule.

| Partition | Plan 30 | Plan 31 | Other known plan | Ambiguous / unclassified | Mean first payment (NTD) |
|---|---:|---:|---:|---:|---:|
| Initial training | 60.9% | 16.8% | 21.5% | 0.8% | 332.2 |
| Validation | 90.1% | 0.0% | 9.4% | 0.6% | 221.6 |

Validation is dominated by 30-day plans and lower first-payment amounts. These are descriptive composition differences, not causal claims about acquisition channels or promotional mechanisms.

Inclusive-active survival risk-set rates are high in both partitions, but **structured monthly-plan comparator** eligibility (risk set ∩ unambiguous observable 30-day plan) diverges with plan mix—for example, about 56% of training customers versus 89% of validation customers at L30 (partition denominators). Expiration-equals-landmark frequency is also higher in training, especially at L30. Comparator denominators will not be exchangeable across partitions without conditioning on observable plan composition.

## 4. Retention and first-churn dynamics

Acquisition-anchored Kaplan–Meier estimates track time to first **effective** churn, ascertained after the 30-day grace period. They are **not** probabilities of currently holding active entitlement.

![Acquisition-anchored Kaplan–Meier survival through H150 for training, validation, and pooled development cohorts.](../figures/acquisition_anchored_km_h150.png)

| Population | $N$ (KM risk set) | Confirmed events | $\widehat S(150)$ |
|---|---:|---:|---:|
| Initial training | 51,417 | 15,506 | 0.698 |
| Validation | 63,921 | 18,146 | 0.716 |
| Development pooled | 115,338 | 33,652 | 0.708 |

One unresolved-anchor customer is excluded from the KM risk set. Pooled H150 first-churn survival is about **0.71**: retention is incomplete well before a half-year horizon.

Landmark-conditional risk sets (customers still inclusively active in the acquisition episode at L30 or L60) show higher residual survival through H150, as expected when conditioning on early entitlement:

| Landmark | $N$ risk (development) | Events | Zero-duration events | $\widehat S$ at residual H150 |
|---|---:|---:|---:|---:|
| L30 | 113,183 | 31,594 | 9,260 | 0.721 at $u=120$ |
| L60 | 98,232 | 16,697 | 1,573 | 0.830 at $u=90$ |

Duration-zero events (effective churn on the landmark date) are material at L30 and must be retained in discrete-time modeling.

## 5. Renewal timing and subscription-cycle structure

Among confirmed acquisition-anchored events in development, residual event times concentrate near billing-aligned ages:

- Quartiles: **30 / 59 / 90** days from acquisition.
- Share on days 0–30: **33.3%**; days 31–60: **21.4%** (of confirmed events).
- Share exactly on a multiple of 30: **37.0%** (of confirmed events).

![Empirical hazard of first effective churn by acquisition age in the development population.](../figures/empirical_hazard_by_acquisition_age.png)

*Grouped interval hazards on half-open acquisition-age intervals \([t_0,t_1)\): (events in the interval) / (customers still at risk at \(t_0\)). Interval lengths differ, so these conditional probabilities are not directly comparable daily rates.*

The plotted quantities are **grouped interval hazards**, not daily hazards: for each half-open acquisition-age interval $[t_0, t_1)$, the estimate is (events with times in the interval) / (customers still at risk at $t_0$), among the KM risk set of 115,338. The interval **[30, 45)** has 14,271 events among 113,408 customers entering the interval, for an empirical hazard ≈ **0.126**. Hazards remain elevated near later cycle intervals. Observable active-entitlement share declines with age while mean cumulative recorded payments rise; training remains higher on cumulative payments, consistent with higher initial ticket size:

![Observable active-entitlement share and mean cumulative recorded payments by customer age, training versus validation.](../figures/entitlement_and_payments_by_age.png)

*As entitlement declines with age, cumulative recorded payments rise—motivating joint retention and early customer-value modeling under a shared acquisition clock.*

At acquisition age 180, partition-averaged active entitlement is about **0.72** (training) versus **0.77** (validation); mean cumulative payments are about **827** NTD versus **684** NTD (complete-follow-up denominators; incomplete follow-up is not coerced to zero).

**Implication.** Billing-aligned event mass and valid landmark duration-zero events favor discrete-time daily hazards over encodings that drop boundary days or assume a smooth continuous baseline without checking cycle structure.

## 6. Reactivation and post-churn behavior

Among the **33,653** development customers with H150-confirmed first churn, **11,084 (32.9%)** show a within-H180 reactivation (observed frequency under a fixed horizon; not a censoring-adjusted probability). Reactivation after confirmation does not erase the original first-churn event.

Remaining H180 recorded payments by observable landmark state (development; full monetary population $N=115{,}339$):

| State | L30 $N$ | L30 remaining NTD | L60 $N$ | L60 remaining NTD |
|---|---:|---:|---:|---:|
| Active | 113,183 | 47,005,574 | 98,232 | 35,754,625 |
| In grace | 2,155 | 325,263 | 15,176 | 1,779,106 |
| Confirmed churned | 0 | 0 | 1,760 | 147,772 |
| Reactivated | 0 | 0 | 170 | 43,016 |
| Unresolved | 1 | 447 | 1 | 298 |

At L30, the observed counts of confirmed-churned and reactivated customers are **zero** in this development sample. Confirmation of acquisition-episode churn by age 30 is possible when the effective churn date is early enough that the confirmation date falls on or before the landmark; it is not structurally impossible under the lifecycle rules. The zeros here are empirical for these cohorts. By L60 both states appear and still contribute remaining payments.

## 7. Recorded payments and early customer-value patterns

Post-first-churn shares of **remaining** H180 payments (retrospective; development):

| Landmark | Population | $N$ | Share of remaining after effective churn |
|---|---|---:|---:|
| L30 | Full monetary | 115,339 | 6.5% |
| L30 | Structured comparator | 85,452 | 6.5% |
| L60 | Full monetary | 115,339 | 8.0% |
| L60 | Structured comparator | 68,319 | 3.4% |

Within the structured comparator, subsequent plan or list-price changes after the landmark are common (plan change ≈ 16.6% at L30 and 11.6% at L60; price change ≈ 20.6% and 15.7%). These are retrospective diagnostics, not landmark predictors.

A minimal historical-mean baseline for remaining recorded payments (fit on training under the initial-fit monetary maturity rule; scored on validation only) yields individual MAE on the order of 140–200 NTD with modest aggregate bias. It is a weak but honest reference for later monetary models, not a final comparison.

## 8. Implications for predictive modeling

1. **Incomplete H150 retention** motivates early landmark prediction among customers still entitled in the acquisition episode.
2. **Billing-cycle concentration** and **duration-zero landmark events** motivate discrete-time hazards with an explicit day-0 index.
3. **Train–validation plan-mix shift** implies that absolute metric levels and structured-comparator coverage are not exchangeable without composition awareness.
4. **Reactivation (~33%)** and **post-churn remaining payments (≈3–8%)** imply that first-episode survival alone cannot recover total remaining recorded value through H180.
5. Landmark-conditional survival and restricted-horizon payment prediction share information rules but require **different estimands and evaluation populations**.

## 9. Limitations

- Descriptive KM uses the administrative observation end; predictive labeling uses historical fit/selection cutoffs ([evaluation protocol](../methodology/evaluation_protocol.md)).
- Observed reactivation frequencies are not IPCW-adjusted.
- No covariate adjustment and no causal interpretation of partition differences.
- Active entitlement by age and landmark state use aligned but different reconstruction grains.
- Results are development-only; held-out generalization is not claimed.

These empirical constraints are carried into the survival and customer-value results chapters.
