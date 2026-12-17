# Analytical Data Dictionary

This appendix summarizes the principal analytical entities and fields used by the pipelines. It is derived from dbt models, lifecycle and landmark construction code, feature catalogs, and modeling configuration. Raw competition schemas are not reproduced in full. Customer-level values are never shown; examples are synthetic where needed.

Related chapters: [data and population](../methodology/data_and_population.md), [lifecycle](../methodology/subscription_lifecycle.md), [evaluation protocol](../methodology/evaluation_protocol.md), [survival modeling](../methodology/survival_modeling.md), [customer value modeling](../methodology/customer_value_modeling.md).

## 1. Entity catalog

| Entity / table | Purpose | Grain | Logical keys | Upstream | Downstream |
|---|---|---|---|---|---|
| `stg_transactions` | Typed source transactions | One ingested row | `(source_file, source_row_number)` | Raw CSVs | Dedupe, events |
| `stg_members` | Membership attributes | One member | `msno` | `members_v3.csv` | Population eligibility |
| `int_transactions_deduplicated` | Within-file exact dedupe | One payload / file | Payload + `source_file` | Staging | Payments, subscription events |
| `int_payment_events` | Recorded eligible payments | One payment | Survivor provenance | Deduped txns | Acquisition, monetary labels |
| `int_customer_acquisition` | First eligible payment | One payer | `msno` | Payments | Population filter |
| `dim_customers` | Analytical population | One customer | `msno` | Acquisition + members | All modeling |
| `int_subscription_events` | Lifecycle event classes | One deduped txn | Representative row keys | Deduped txns | Reconstruction |
| `int_entitlement_intervals` | Claimed coverage updates | Interval | `(msno, episode_id, interval_id)` | Reconstruction | Diagnostics |
| `int_subscription_episodes` | Episode summaries | Episode | `(msno, episode_id)` | Reconstruction | Churn / reactivation |
| `int_customer_lifecycle` | Customer lifecycle summary | Customer | `msno` | Episodes | Landmarks |
| Landmark analytical table | Point-in-time features + labels | `(msno, landmark_days)` | `(msno, landmark_days)` | Lifecycle + payments | Survival / monetary |
| `survival_customers` (interim) | Modeling customer table | `(msno, landmark_days)` | `(msno, landmark_days)` | Landmarks + as-of labels | KM, logistic models |
| Person-period train rows | Discrete-time likelihood | `(msno, landmark, residual_day)` | Composite | Survival customers | Model fitting |
| Validation prediction grid | Full residual grid | `(msno, landmark, residual_day)` | Composite | Survival customers | Scoring |

Customer-level parquet/DuckDB outputs remain local and unpublished.

## 2. Identifiers and partitions

| Field | Type (logical) | Definition | Role |
|---|---|---|---|
| `msno` | string | Source customer identifier | Key (never a model feature) |
| `landmark_days` | int | Landmark age $L \in \{30,60\}$ | Key / design |
| `temporal_partition` | string | `initial_train`, `validation`, `held_out`, `outside_primary` | Split metadata |
| `acquisition_date` | date | First recorded eligible payment date $A$ | Time origin |
| `registration_date` | date | Membership registration used for eligibility | Eligibility |
| `population_id` | string | Analytical population tag (`population_c`) | Metadata |

## 3. Payment and acquisition fields

| Field | Definition | Units | Timing | Nulls | Role |
|---|---|---|---|---|---|
| `actual_amount_paid` (source) | Amount on the transaction | NTD | Transaction date | — | Raw |
| Eligible payment flag | `actual_amount_paid > 0` and `is_cancel = 0` after dedupe | — | Transaction date | — | Derived rule |
| `acquisition_date` | Date of first eligible payment | date | Known at acquisition | Never in population | Anchor |
| `first_payment_day_ambiguous` | Distinct eligible payloads share acquisition date | bool | Acquisition day | Never | Quality |
| `registration_to_acquisition_days` | Registration to acquisition delay | days | Known at acquisition | Null if registration unavailable | Predictor (Full) |

## 4. Lifecycle and entitlement fields

| Field | Definition | Timing | Role |
|---|---|---|---|
| `is_cancel` | Source cancellation flag | Transaction date | Lifecycle input |
| `membership_expire_date` | Expiration associated with the transaction | Transaction date | Entitlement input |
| `entitlement_valid` | Expire parseable, $\ge$ txn date, and within configured bounds 2015-01-01 – 2030-12-31 | Transaction date | Update eligibility |
| Episode `last_expire_date` | Current expiration date after updates | As reconstructed | State |
| `effective_churn_date` | $E$: expiration date when not renewed within grace | Outcome | Target timing |
| `confirmation_date` | $E + 30$ | Outcome | Ascertainment |
| `landmark_lifecycle_state` | Acquisition-anchored observable state at landmark | End of landmark day (prefix) | Eligibility / diagnostics |
| `remaining_entitlement_days` | $r$: acquisition-episode last expiration date minus landmark when observably active ($r = 0$ if expiration equals landmark) | Landmark | Predictor (Temporal + Full) |
| `survival_risk_set_eligible` | Inclusive-active first-episode risk-set flag | Landmark | Eligibility |
| `structured_comparator_eligible` | Risk set ∩ unambiguous observable 30-day plan | Landmark | Eligibility (population \(S\)) |
| `prefix_acquisition_anchor_unresolved` | Prefix-only unresolved acquisition entitlement | Landmark | Quality / exclusion |

## 5. Landmark predictor allowlist (survival)

Approved static / history predictors available at landmark $T$ (transaction prefix $\le T$):

| Field | Definition | Null semantics | Spec |
|---|---|---|---|
| `remaining_entitlement_days` | Days from landmark to observable acquisition-episode expiration when active | Null if not active first-episode / expiration missing | Temporal + Full |
| `observable_plan_days` | Plan length from latest unambiguous entitlement update | Null if missing or same-day plan ambiguity | Full |
| `observable_plan_list_price` | List price paired with observable plan | Null with plan | Full |
| `observable_is_auto_renew` | Auto-renew flag from same update | Null with plan | Full |
| `observable_plan_ambiguous` | Same-day conflicting plan attributes | Boolean | Full |
| `cum_observed_payment_amount_ntd` | Sum of eligible payments with $A \le t \le T$ | Never null (zero allowed) | Full |
| `n_observed_payments` | Count of eligible payments through $T$ | Never null | Full |
| `n_observed_transactions` | Count of subscription events through $T$ | Never null | Full |
| `last_eligible_payment_amount_ntd` | Latest eligible payment amount on/before $T$ | Null if none | Full |
| `mean_eligible_payment_amount_ntd` | Mean eligible payment amount through $T$ | Null if none | Full |
| `days_since_last_payment` | Landmark minus latest eligible payment date | Null if none | Full |
| `days_since_last_transaction` | Landmark minus latest event date | Null if none | Full |
| `n_cancel_events_observed` | Count of cancel events through $T$ | Never null | Full |
| `n_renewal_like_events_observed` | Count of non-cancel entitlement-valid post-acquisition events through $T$ | Never null | Full |
| `had_observable_plan_change` | ≥2 distinct unambiguous plan_days in acquisition episode through $T$ | False if <2 | Full |
| `registration_to_acquisition_days` | Registration to acquisition | Null if registration unavailable | Full |

### Temporal design features (constructed at residual day $d$)

| Feature | Definition |
|---|---|
| `residual_day__*` | One-hot residual day (day 0 reference dropped) |
| `r_known` | Indicator that remaining entitlement $r$ is known |
| Scaled `remaining_entitlement_days` | Train-standardized $r$ (missing filled at train mean for the scaled channel) |
| Before / equals / after indicators | $d < r$, $d = r$, $d > r$ when $r$ known |

Optimization may drop all-ones / all-zero columns in the design matrix while mapping coefficients back to this vocabulary.

### Categorical encoding notes

For `observable_plan_days` (and any other static categoricals in the Full specification): training levels with fewer than 50 customers collapse to `__OTHER__`; missing values use `__NA__`; validation levels absent from the kept training vocabulary also map to `__OTHER__`.

## 6. Survival outcome fields

| Field | Definition | Role |
|---|---|---|
| `outcome_usable` | Label usable under cutoff $C_{\mathrm{obs}}$ | Eligibility for likelihood / scoring |
| `event_indicator` | 1 = confirmed residual event; 0 = event-free / censored usable path | Target |
| `residual_duration_days` | Calendar days from landmark to effective event or censor date (may be 0) | Target timing |
| `outcome_class` | Detailed label class (confirmed, unconfirmed censored, unresolved, …) | Diagnostics |
| `observation_cutoff` | $C_{\mathrm{obs}}$ used for as-of labeling | Metadata |
| `followup_complete_h150` | Whether H150 was fully ascertainable under $C_{\mathrm{obs}}$ | Diagnostics |

## 7. Monetary populations, labels, and prediction components

Landmark monetary fields follow the evaluation-protocol identity ([customer value modeling](../methodology/customer_value_modeling.md)):

| Field (logical) | Definition | Role |
|---|---|---|
| Observed H180 payments through $T$ | Eligible payments with $A \le t \le T$ | Known component \(P(T)\) |
| Remaining H180 payments after $T$ | Eligible payments with \(T < t \le A+180\) | Primary target \(Y_L\) |
| Total H180 payments | Eligible payments with \(A \le t \le A+180\) | Reconciliation |
| Monetary maturity flag | \(A+180\) on/before the relevant observation end | Eligibility for population \(F\) |
| Population \(F\) | Mature customers with usable \(Y_L\) | Full monetary evaluation |
| Population \(R\) | \(F\) ∩ inclusive-active first-episode survival risk set | Survival-conditioned scoring |
| Population \(S\) | \(R\) ∩ unambiguous observable 30-day plan at \(T\) | Structured renewal support |

Incomplete follow-up → null remaining target (never coerced zero).

### 7.1 Model families (identifiers)

| Identifier | Descriptive name | Typical score columns |
|---|---|---|
| B0 / B0-R / B0-S | Frozen historical mean by population and landmark | Constant mean \(\widehat Y\) |
| D1 | Ridge regression | Linear \(\widehat Y\) |
| D2 / D2-R | Direct histogram gradient boosting (F-trained / R-trained) | Nonlinear \(\widehat Y\) |
| D3 | Two-part (occurrence × positive amount) | \(\widehat p \times \widehat m\) |
| S1 | Structured renewal (H150 support) | Schedule × price proxy × survival weights |
| S2a | Survival-conditioned (binary terminal scenarios) | Scenario regressions × scenario probabilities |
| S2b | Survival-conditioned (multi-interval churn-time scenarios) | Interval regressions × interval probabilities |
| Hybrid-S2a / Hybrid-S2b | Route \(R\) through S2*; complement \(F\setminus R\) through D2 | Routed \(\widehat Y\) |

Scenario probabilities are derived from landmark-conditional survival curves; realized future scenarios are never used at inference. Nonnegative projection may be applied to scored remaining-payment predictions before RMSE evaluation.

### 7.2 Retrospective diagnostic flags (not prediction-time features)

| Concept | Definition | Use |
|---|---|---|
| Subsequent plan/price change | Observable plan or price differs after \(T\) within the payment window | Retrospective error concentration |
| Commercial-transition groups | Prespecified retrospective partitions of customers by later billing path | Descriptive SSE / bias shares |

These flags depend on future events relative to \(T\) and must not be treated as landmark features.

## 8. Extension notes

Preserve the distinction between raw source columns, point-in-time predictors, eligibility flags, evaluation labels, and model score columns. Customer-level prediction frames remain local and unpublished.
