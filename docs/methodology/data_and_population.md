# Data Sources and Analytical Population

Subscription businesses need early estimates of retention and monetization for recently acquired customers, before cohorts have fully matured. This chapter defines the data sources, payment rules, and analytical customer population that support those estimates: what information is available, how recorded payments are identified, and which customers enter the predictive analyses. Companion chapters describe [subscription lifecycle reconstruction](subscription_lifecycle.md), the [temporal evaluation protocol](evaluation_protocol.md), [survival modeling](survival_modeling.md), and [customer value modeling](customer_value_modeling.md). Field-level definitions appear in the [analytical data dictionary](../appendices/data_dictionary.md).

## 1. Research setting

The present work studies how early transaction and entitlement history can support:

- Description of retention, renewal timing, and reactivation.
- Prediction of time to first effective churn after early landmarks.
- Estimation of remaining recorded payments over a restricted horizon through acquisition day 180.

The survival analysis targets landmark-conditional first-churn risk among customers who remain observably entitled in their acquisition episode. Monetary modeling reuses the same acquisition population, landmarks, and information rules under different eligibility filters and targets, as fixed in the evaluation protocol and [customer value modeling](customer_value_modeling.md).

## 2. Dataset origin and scope

### 2.1 Source

The project uses the [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data) dataset, subject to the competition rules. Reproduction requires independent acquisition of the source files through Kaggle. This repository does not redistribute Competition Data.

The analysis is an independent educational and methodological research project. It is not affiliated with or endorsed by KKBox or Kaggle.

### 2.2 Tables used

| File | Role |
|---|---|
| `transactions.csv` | Primary transaction history (documented coverage through 2017-02-28) |
| `transactions_v2.csv` | Additional / refreshed transactions (documented coverage through 2017-03-31); retained as a separate source file |
| `members_v3.csv` | Membership attributes, including registration date |

User listening logs are intentionally excluded. Engagement modeling from daily logs is out of scope for the present study.

Pinned inputs are combined with `UNION ALL` after staging. The later file includes earlier historical records; blind concatenation without provenance is incorrect. On the pinned inputs used for this project, cross-file exact payload overlap is zero.

### 2.3 Observation coverage

Observed transaction activity spans calendar dates from **2015-01-01** through **2017-03-31** under the project’s administrative observation end. Membership registration dates are used for population eligibility when they fall within the same observed coverage window.

Amounts are recorded in **New Taiwan dollars (NTD)** as provided in the source. Recorded amounts are not interpreted as recognized revenue, cash receipts, contribution margin, or profit.

### 2.4 Membership attributes

`registration_init_time` is treated as a historically dated field for eligibility and for a registration-to-acquisition delay feature. Undated demographic fields (`city`, `bd`, `gender`, `registered_via`) are retained for audit only and are **not** used as point-in-time predictors, because their historical availability at prediction time cannot be established from the source.

## 3. Payment contract

### 3.1 Recorded eligible payments

After staging and within-file exact deduplication, a **recorded eligible payment** is a transaction satisfying:

$$
\texttt{actual\_amount\_paid} > 0 \quad\text{and}\quad \texttt{is\_cancel} = 0.
$$

Payment sums use `actual_amount_paid` in NTD. Cancellations and zero-amount rows remain in the transaction foundation for lifecycle reconstruction but are excluded from payment totals.

### 3.2 Normalization rules

| Topic | Rule |
|---|---|
| Source combination | `transactions.csv` ∪ `transactions_v2.csv` via `UNION ALL`, with per-row provenance |
| Deduplication | Exact payload dedupe **within each source file**; provenance retained |
| Same-day payments | Distinct same-day payloads are preserved (not collapsed to one row) |
| Negative amounts | Quarantined for review (none on the pinned inputs) |
| Invalid expiration dates | Do **not** invalidate monetary eligibility; flagged for lifecycle quality handling |
| Cancellation | Not treated as an automatic refund or as automatic churn |

### 3.3 Interpretation limits

The monetary target used later in the evaluation protocol is a **restricted-horizon sum of recorded eligible payments**. It is a defensible proxy for observed monetization in the competition records. It is not equivalent to accounting revenue, verified cash, or unrestricted lifetime value.

## 4. Analytical population

### 4.1 Paid-acquisition working population

The primary analysis population consists of customers who:

1. Have a matched membership record with a parseable registration date.
2. Have registration date within observed coverage **2015-01-01 – 2017-03-31**.
3. Have at least one recorded eligible payment.
4. Have **first observed eligible payment on or after registration**.

On the pinned inputs, this population contains **661,238** customers. In implementation schemas the population identifier is `population_c`; throughout this documentation it is the **registration-aligned paid-acquisition population**.

First eligible payment is computed over the full available payment history **before** applying registration-coverage filters. Pre-registration payments are not discarded merely to manufacture eligibility.

### 4.2 Acquisition anchor

The **acquisition date** $A$ is the calendar date of the customer’s first recorded eligible payment. All landmarks and restricted horizons are measured from $A$, not from registration.

This construction reduces left-censoring from customers who appear mid-history, but it does **not** prove true commercial acquisition timing. Customers may have unobserved prior subscriptions outside the data window. The population is not a census of all KKBox customers.

### 4.3 Exclusions (pinned inputs)

| Exclusion | Count |
|---|---:|
| Customers with ≥1 eligible payment (pre-filter) | 1,790,041 |
| Missing membership | 205,911 |
| Registration outside observed coverage | 922,860 |
| First pay before registration (within coverage) | 32 |
| **Registration-aligned paid-acquisition population** | **661,238** |

When multiple distinct eligible payment payloads share the acquisition date, the acquisition day is marked ambiguous and no authoritative first plan is invented from that day alone (**3,922** such customers in the analytical population).

## 5. Analytical data construction

### 5.1 Conceptual flow

```text
Source transactions + membership
  → staged typed events with provenance
  → within-file deduplicated transactions
  → recorded eligible payments + acquisition dates
  → subscription events / entitlement intervals / episodes
  → customer landmarks (features, eligibility, labels)
  → survival and monetary analytical tables
```

Implementation uses DuckDB with dbt for SQL models and Python for lifecycle reconstruction and modeling pipelines. Customer-level tables remain local and unpublished; only reviewed aggregates are candidates for publication.

### 5.2 Entity grains

| Entity | Grain | Role |
|---|---|---|
| Staged transactions | `(source_file, source_row_number)` | Typed source rows |
| Deduplicated transactions | Payload within source file | Conservation of distinct events |
| Payment events | One eligible payment | Monetary facts |
| Customers (analytical population) | One `msno` | Acquisition and registration eligibility |
| Subscription events | One deduplicated transaction | Lifecycle inputs |
| Entitlement intervals | `(msno, episode_id, interval_id)` | Claimed coverage after updates |
| Subscription episodes | `(msno, episode_id)` | Episode start, expiration, churn, reactivation |
| Customer landmarks | `(msno, landmark_days)` | Point-in-time features, eligibility, labels |
| Survival customer table | `(msno, landmark_days)` | Residual outcomes + predictors for modeling |
| Person-period training rows | `(msno, landmark_days, residual_day)` | Discrete-time likelihood expansion |

### 5.3 Downstream uses

- Descriptive cohort and retention analysis uses development partitions of the analytical population.
- Survival modeling uses inclusive-active landmark risk sets and as-of observation cutoffs ([evaluation protocol](evaluation_protocol.md)).
- Monetary models use remaining H180 recorded payments for mature customers, retaining churned and reactivated members in the full monetary evaluation population ([customer value modeling](customer_value_modeling.md)).

## 6. Data quality and limitations

Principal safeguards include provenance-preserving ingestion, within-file dedupe conservation tests, payment positivity / no-cancel-in-payments tests, membership key uniqueness, and registration-consistency checks for the analytical population (dbt and synthetic pytest fixtures).

Material limitations:

- Calendar-day resolution without authoritative intraday chronology.
- Finite observation window and possible left-entry of historical customers.
- Cancellation flags that are not automatically churn or refunds.
- Expiration anomalies that require lifecycle quality handling.
- Undated demographics unsuitable as point-in-time predictors.
- Licensed data that cannot be redistributed with the repository.

These constraints motivate explicit lifecycle rules, point-in-time feature construction, and chronological evaluation rather than random splits of customers.
