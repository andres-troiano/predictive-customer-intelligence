# Predictive Customer Intelligence

**Early customer value prediction, subscription survival and churn modeling with KKBox data**

How early can we predict customer value?

How much will a new subscriber pay over their first six months? Can we predict that from their first month of activity? How much accuracy do we gain by waiting another month?

This project investigates those questions using subscription and payment histories from [KKBox](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge), a music streaming service. It reconstructs subscription lifecycles, models first-episode churn with discrete-time survival methods, and predicts remaining recorded eligible payments through day 180 from acquisition. It also examines whether explicitly modeling churn improves customer-value forecasts.

The final evaluation covers **80,799** customers acquired in a later time period. Models were refit on earlier acquisitions and held-out predictions were frozen before outcomes were scored.

## Key findings

Held-out results for remaining eligible payments through acquisition day 180 (New Taiwan dollars), scored with a nonnegative projection of model outputs:

- Direct gradient boosting reduced MSE by about **20%** at day 30 and **38%** at day 60 relative to a frozen historical-mean baseline on the full mature population.
- Waiting until day 60 reduced that direct model’s MSE by about **43%** on the same customers, reflecting both a shorter remaining payment window and additional observed history.
- Survival-conditioned monetary prediction improved over a specialized direct model trained on the survival risk set, reversing the development-validation ordering for that primary comparison.
- At day 60, **7.9%** of customers with a subsequent plan or price change (identified retrospectively over the payment window) accounted for **52.5%** of the direct model’s squared error. This is a retrospective diagnostic, not a prediction-time feature.
- In the day-60 survival population, the highest-risk **20%** under the Full survival model captured about **63%** of first-episode churn through day 150, while absolute survival probabilities substantially overstated churn (about −7 percentage points at the terminal horizon).

Recorded eligible payments are not accounting revenue or profit. First-episode churn is not lifetime value. No causal campaign effects are claimed.

## Prediction task and timeline

| Item | Definition |
|---|---|
| Acquisition date \(A\) | First recorded eligible payment |
| Landmarks | Day 30 and day 60 after acquisition (\(T = A + L\)) |
| Survival horizon | Day 150 from acquisition |
| Monetary horizon | Day 180 from acquisition |
| Primary monetary target | Remaining eligible payments after the landmark through day 180 |
| Held-out acquisitions | 2016-07-01 through 2016-09-30 |
| Observation end | 2017-03-31 |

Models use only information available at the landmark. Development data support selection; a pooled final refit precedes held-out scoring. Populations nest: structured monthly-plan customers \(S\) ⊆ survival risk set \(R\) ⊆ mature monetary population \(F\).

## Modeling approaches

| Family | Role |
|---|---|
| Historical mean | Frozen development baseline by population and landmark |
| Ridge regression | Linear regularized direct prediction |
| Histogram gradient boosting | Nonlinear direct prediction |
| Two-part model | Payment occurrence × positive amount |
| Structured renewal | Schedule × price proxy with survival weights (day-150 support) |
| Survival-conditioned models | Scenario-specific payment regressions marginalized with survival probabilities |
| Hybrid predictors | Survival-conditioned predictions on the risk set; direct predictions elsewhere |

Survival models include a train-fitted Kaplan–Meier reference and nested discrete-time logistic hazards (timing-only versus fuller history). Methods: [Customer Value Modeling](docs/methodology/customer_value_modeling.md), [Discrete-Time Survival Modeling](docs/methodology/survival_modeling.md).

## Held-out monetary results (full mature population)

RMSE and MSE skill for remaining payments through day 180. Skill is \(1 - \mathrm{MSE}/\mathrm{MSE}_{\mathrm{baseline}}\) using the frozen historical mean for this population (not the held-out mean).

| Model | Day 30 RMSE | Day 30 skill | Day 60 RMSE | Day 60 skill |
|---|---:|---:|---:|---:|
| Historical mean | 297.6 | 0.000 | 254.7 | 0.000 |
| Ridge | 279.4 | 0.119 | 199.8 | 0.385 |
| Direct gradient boosting | 265.7 | 0.203 | 200.3 | 0.381 |
| Two-part | 262.9 | 0.219 | 197.8 | 0.397 |
| Hybrid (binary survival scenarios) | 260.4 | 0.234 | 197.9 | 0.396 |
| Hybrid (multi-interval scenarios) | 259.7 | 0.238 | 197.9 | 0.396 |

Nine primary paired RMSE contrasts use 10,000 customer bootstraps with Bonferroni-adjusted intervals. Eight adjusted intervals exclude zero; the day-60 multi-interval versus binary survival-conditioned contrast on the risk set is inconclusive. Details: [Early Customer Value Prediction](docs/research/customer_value_results.md).

## Limitations and practical implications

- **Calibration.** Survival ranking is useful, but absolute day-150 probabilities overstate churn on held-out data and should not be plugged naively into economic formulas.
- **Failure modes.** A small share of customers with later commercial transitions concentrates squared error and aggregate underprediction; those transitions are not known at the landmark.
- **Objectives differ.** The preferred architecture depends on whether the goal is individual RMSE, ranking, aggregate forecasting, or calibrated probabilities—there is no universal winner.
- **Scope.** One held-out acquisition window; customer bootstrap uncertainty is not uncertainty across future calendars or refits; listening behavior is out of scope.

## Documentation

### Methodology

| Document | Contents |
|---|---|
| [Data Sources and Analytical Population](docs/methodology/data_and_population.md) | Dataset, payments, analytical population |
| [Subscription Lifecycle Reconstruction](docs/methodology/subscription_lifecycle.md) | Entitlement, episodes, churn, grace |
| [Temporal Evaluation Protocol](docs/methodology/evaluation_protocol.md) | Partitions, landmarks, freeze, bootstrap, primary contrasts |
| [Discrete-Time Survival Modeling](docs/methodology/survival_modeling.md) | Hazards, likelihood, preprocessing |
| [Customer Value Modeling](docs/methodology/customer_value_modeling.md) | Monetary targets, architectures, error propagation |

### Research

| Document | Contents |
|---|---|
| [Customer Retention, Renewal Timing and Reactivation](docs/research/retention_analysis.md) | Descriptive cohorts and payments |
| [Predicting Subscription Churn with Discrete-Time Survival Models](docs/research/survival_results.md) | Survival validation and held-out evaluation |
| [Early Customer Value Prediction](docs/research/customer_value_results.md) | Held-out monetary results and diagnostics |

### Appendices and reproducibility

| Document | Contents |
|---|---|
| [Analytical Data Dictionary](docs/appendices/data_dictionary.md) | Entities, predictors, outcomes |
| [Numerical Optimization and Convergence Diagnostics](docs/appendices/numerical_optimization.md) | Convergence case study |
| [Reproducing the Analysis](docs/reproducibility.md) | Setup, data access, pipeline commands |

## Getting started

```bash
uv sync --extra dev
# Place Kaggle extracts under data/raw/kkbox/ (see reproducibility guide)
uv run python scripts/run_m1a.py
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py
```

Later stages cover survival modeling, monetary fitting, held-out inference, and evaluation. Licensed KKBox Competition Data must be obtained independently and are not redistributed. Customer-level predictions remain local. See [Reproducing the Analysis](docs/reproducibility.md).

## Dataset attribution

Source: [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge). Competition Data remain under Kaggle/competition rules and are not redistributed here. Independent research; not affiliated with or endorsed by KKBox or Kaggle. No software license is declared in this repository at present.
