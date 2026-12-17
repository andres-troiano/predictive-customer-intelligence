# Predictive Customer Intelligence

**Early customer value prediction, subscription survival and churn modeling with KKBox data**

How much will a new subscriber pay over their first six months? Can we predict that from their first month of activity? How much accuracy do we gain by waiting another month? And does modeling first-episode churn improve early payment forecasts?

This project investigates those questions using subscription and payment histories from [KKBox](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge), a music streaming service. It reconstructs subscription lifecycles, models first-episode churn with discrete-time survival methods, and predicts remaining recorded eligible payments through day 180 from acquisition.

The final evaluation covers **80,799** customers acquired in a later time period. Models were refit on earlier acquisitions and held-out predictions were frozen before outcomes were scored.

## Key findings

Held-out results for remaining eligible payments through acquisition day 180 (New Taiwan dollars, NTD):

- Direct gradient boosting reduced mean squared error (MSE) by about **20%** at day 30 and **38%** at day 60 relative to a historical-mean baseline.
- Waiting until day 60 reduced that direct model’s MSE by about **43%** on the same customers, reflecting both a shorter remaining payment window and additional observed history.
- **Survival to value.** On the survival risk set, binary survival-conditioned payment prediction reduced held-out RMSE by about **6.8** NTD at day 30 and **5.0** NTD at day 60 relative to a specialized direct model trained on that same risk set—reversing the development-validation ordering. Better survival probability scores did not consistently yield better monetary forecasts: when the same payment regressions are paired with Full versus Temporal survival weights, interactions between probability errors and conditional-payment errors can reverse which source looks better on payment MSE. Details: [Early Customer Value Prediction](docs/research/customer_value_results.md).
- At day 60, **7.9%** of customers subsequently changed plan or price within the remaining-payment window through day 180. They accounted for **52.5%** of the direct model’s squared error (and about **72%** of its net underprediction). This is a retrospective diagnostic, not a prediction-time feature.
- In the day-60 survival risk set, predicted day-150 churn averaged about **19%** versus about **12%** observed. The highest-risk **20%** under the Full survival model captured **62.8%** of those first-episode churn events.

Recorded eligible payments are not accounting revenue or profit. First-episode churn is not lifetime value. No causal campaign effects are claimed.

![Customers who subsequently changed plan or price: share of customers, squared error, and net underprediction at Day 30 and Day 60.](docs/figures/commercial_transition_shares.png)

*Held-out direct boosting on remaining payments through day 180. Plan/price-change membership is retrospective. The underprediction share is that group’s contribution to total signed underprediction.*

## Prediction task and timeline

![Prediction windows from customer acquisition: observed history, remaining payments through day 180, survival through day 150, and the day-150 confirmation window through day 180.](docs/figures/experimental_timeline.png)

*An effective churn event at acquisition age $t$ needs 30 subsequent days for confirmation, so a day-150 event can be confirmed by day 180. Landmark-day payments are excluded from the remaining-payment target.*

| Item | Definition |
|---|---|
| Acquisition date | First recorded eligible payment |
| Landmarks | Day 30 and day 60 after acquisition |
| Survival horizon | Day 150 from acquisition |
| Monetary horizon | Day 180 from acquisition |
| Primary monetary target | Remaining eligible payments after the landmark through day 180 |
| Held-out acquisitions | 2016-07-01 through 2016-09-30 |
| Observation end | 2017-03-31 |

Predicted total payments through day 180 equal observed payments up to the landmark plus predicted remaining payments afterward. Because those early payments are already known, the forecast error for the total equals the error for the remaining amount at that landmark.

Models use only information available at the landmark. Development data support selection; a pooled final refit precedes held-out scoring. Populations nest: structured monthly-plan customers (S) ⊆ survival risk set (R) ⊆ mature monetary population (F).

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

Methods: [Customer Value Modeling](docs/methodology/customer_value_modeling.md), [Discrete-Time Survival Modeling](docs/methodology/survival_modeling.md).

## Held-out monetary results (full mature population F)

![How much each model reduces MSE versus the frozen historical mean on the held-out full population.](docs/figures/heldout_mse_skill_F.png)

*At day 60, architecture differences shrink: Ridge is competitive with direct boosting on RMSE, and the listed models cluster near 38–40% MSE skill. These are descriptive point estimates, not equivalence tests.*

RMSE (NTD) and MSE skill for remaining payments through day 180. Skill is $1 - \mathrm{MSE}/\mathrm{MSE}_{\mathrm{baseline}}$ using the frozen historical mean for F (not the held-out mean).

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

- Survival ranking is useful, but absolute day-150 probabilities overstate churn on held-out data and need further calibration assessment before operational use.
- A small retrospective share of customers with later commercial transitions concentrates squared error and aggregate underprediction.
- Preferred architecture depends on RMSE, ranking, aggregate forecasting, or calibrated probabilities.
- One held-out acquisition window; customer bootstrap uncertainty is not uncertainty across future calendars or refits.

## Documentation

| Document | Contents |
|---|---|
| [Data and population](docs/methodology/data_and_population.md) | Dataset and analytical population |
| [Subscription lifecycle](docs/methodology/subscription_lifecycle.md) | Entitlement, episodes, churn, grace |
| [Evaluation protocol](docs/methodology/evaluation_protocol.md) | Partitions, freeze, bootstrap, primary contrasts |
| [Survival modeling](docs/methodology/survival_modeling.md) | Discrete-time hazards |
| [Customer value modeling](docs/methodology/customer_value_modeling.md) | Monetary targets and architectures |
| [Retention analysis](docs/research/retention_analysis.md) | Descriptive cohorts |
| [Survival results](docs/research/survival_results.md) | Validation and held-out survival |
| [Customer value results](docs/research/customer_value_results.md) | Held-out monetary findings |
| [Data dictionary](docs/appendices/data_dictionary.md) | Fields and entities |
| [Numerical optimization](docs/appendices/numerical_optimization.md) | Convergence case study |
| [Reproducibility](docs/reproducibility.md) | Setup, tests, and pipeline entry points |

## Getting started

```bash
uv sync --extra dev
uv run pytest -q   # synthetic fixtures; no KKBox data required
# Place Kaggle extracts under data/raw/kkbox/ only if rebuilding analyses
# (see docs/reproducibility.md)
```

Stack: Python ≥3.11, `uv`, DuckDB/dbt, pandas, NumPy, SciPy, scikit-learn, matplotlib. Full experimental stages are documented in [Reproducibility](docs/reproducibility.md). Public figures ship as PNG/SVG under `docs/figures/`. Licensed KKBox Competition Data must be obtained independently. Customer-level predictions and evaluation artifacts remain local.

## Dataset attribution

Source: [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge). Competition Data remain under Kaggle/competition rules and are not redistributed here. Independent research; not affiliated with or endorsed by KKBox or Kaggle.
