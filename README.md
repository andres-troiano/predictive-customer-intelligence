# Predictive Customer Intelligence

How early can we identify customers who are likely to churn? How much can their first few weeks of subscription activity tell us about later retention—and, eventually, about remaining recorded payments?

This project studies those questions using transaction histories from [KKBox](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge), a music streaming subscription service. It reconstructs subscription lifecycles, describes cohort retention and reactivation, and fits discrete-time survival models under a shared chronological evaluation design. At **30 days after acquisition**, among validation customers still observably entitled in their first subscription episode, the highest-risk **20%** account for about **44.5%** of first-churn events through acquisition day **150** (including churn on the prediction day itself). That result is development validation performance, not final out-of-time evaluation.

Restricted-horizon prediction of remaining recorded payment **amounts** and held-out scoring are specified but not yet complete. Cancellation, expiration, and confirmed churn are kept distinct. Listening logs are out of scope. Competition data are acquired independently and not redistributed here.

## Research questions

- How does first-episode churn risk evolve over early tenure?
- How much signal is in early billing timing and transaction history?
- Can high-risk customers be identified before day 150 from acquisition?
- How reliable are the resulting survival probabilities?
- What do these patterns imply for estimating remaining recorded payments?

## Key findings

Descriptive results use development acquisitions only (held-out excluded). Predictive metrics use the corrected validation experiment.

- About **71%** of development customers remain free of confirmed first-episode churn through day 150 from acquisition.
- Churn concentrates near **monthly billing boundaries**.
- About **one-third** of customers with confirmed first churn by day 150 reactivate within 180 days of acquisition.
- Models that use early subscription timing beat a population Kaplan–Meier benchmark; adding plan, payment, and history features improves further.
- Absolute survival probabilities remain imperfectly calibrated locally, so they should not be plugged naively into economic formulas.

## Approach

The pipeline (Python, DuckDB/dbt, NumPy/SciPy/scikit-learn, managed with [`uv`](https://docs.astral.sh/uv/)):

1. Ingest transactions and membership records with quality checks.
2. Define a registration-aligned paid-acquisition population and recorded eligible payments.
3. Reconstruct entitlement, episodes, effective churn, a 30-day grace confirmation rule, and reactivation.
4. Build point-in-time customer snapshots at **day 30** and **day 60** after acquisition (L30 / L60).
5. Evaluate under chronological acquisition windows.
6. Benchmark with Kaplan–Meier and fit nested discrete-time logistic hazards (timing-only vs fuller history).
7. Assess ranking, calibration, risk concentration, and uncertainty.

Billing-aligned churn and valid same-day (day-zero) events motivate discrete-time daily hazards. Primary survival evaluation runs through **day 150** from acquisition (H150). Planned monetary labels use recorded payments through **day 180** (H180).

## Selected predictive results

Corrected validation results for customers still entitled in their first episode at the landmark. **Mean Daily Brier** averages daily squared survival errors over the remaining days through day 150—**lower is better**. Risk capture is the share of day-150 first-churn events among the highest-risk targeting fraction.

| Metric | Day 30 | Day 60 |
|---|---:|---:|
| Validation customers | 62,973 | 55,224 |
| Kaplan–Meier Mean Daily Brier | 0.156 | 0.102 |
| Temporal model Mean Daily Brier | 0.138 | 0.100 |
| Full model Mean Daily Brier | 0.128 | 0.092 |
| Relative Brier improvement over KM | 18.1% | 10.0% |
| ROC AUC at day 150 | 0.781 | 0.793 |
| Churn captured in highest-risk 20% | 44.5% | 50.7% |

Day 30 and day 60 scores are not directly comparable: the eligible populations and remaining horizons differ. Validation informed regularization selection; final held-out evaluation remains pending. No causal retention, revenue, or ROI claims are made.

## Selected visualizations

![First-churn Kaplan–Meier survival from acquisition through day 150 for training, validation, and pooled development cohorts, with stepped declines near billing cycles.](docs/figures/acquisition_anchored_km_h150.png)

*First-episode churn survival from acquisition. Steps near 30-day multiples show billing-aligned concentration; pooled survival at day 150 is about 0.71.*

![Cumulative gains at the 30-day landmark: share of day-150 churn events captured versus population fraction targeted by predicted risk.](docs/figures/risk_capture_h150_l30.png)

*At day 30, targeting the highest-risk fifth of eligible validation customers captures about 45% of first-churn events through day 150 (ranking only—not treatment uplift).*

## Numerical reliability

An earlier sparse logistic fit had not fully converged to the intended regularized objective. After independent correction, about **78.7%** of day-30 Full-model validation customers saw more than a one percentage-point change in estimated day-150 survival. Convergence therefore matters for probability estimates, not only for optimization diagnostics. Local calibration problems remain after the fix. Details: [Numerical Optimization and Convergence Diagnostics](docs/appendices/numerical_optimization.md).

## Documentation

### Methodology

| Document | Contents |
|---|---|
| [Data Sources and Analytical Population](docs/methodology/data_and_population.md) | Dataset, payments, analytical population |
| [Subscription Lifecycle Reconstruction](docs/methodology/subscription_lifecycle.md) | Entitlement, episodes, churn, grace |
| [Temporal Evaluation Protocol](docs/methodology/evaluation_protocol.md) | Partitions, landmarks, metrics, leakage rules |
| [Discrete-Time Survival Modeling](docs/methodology/survival_modeling.md) | Hazards, likelihood, preprocessing, optimization |

### Research

| Document | Contents |
|---|---|
| [Customer Retention, Renewal Timing and Reactivation](docs/research/retention_analysis.md) | Cohorts, retention, reactivation, payments |
| [Predicting Subscription Churn with Discrete-Time Survival Models](docs/research/survival_results.md) | Validation performance, calibration, uncertainty |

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
uv run python scripts/run_m3a.py
uv run python scripts/run_m3_corrected.py
```

The corrected survival pipeline does not require historical SAGA artifacts. Licensed data must be obtained independently; customer-level outputs stay local. Full external clean-clone reproduction has not yet been independently verified. See [Reproducing the Analysis](docs/reproducibility.md).

## Scope and limitations

Transaction and membership data only; finite observation window; calendar-day resolution; chronological composition shift between training and validation; remaining local miscalibration; first-episode survival ≠ total customer value under reactivation. Monetary modeling and held-out evaluation are still pending.

## Dataset attribution

Source: [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge). Competition Data remain under Kaggle/competition rules and are not redistributed here. Independent research; not affiliated with or endorsed by KKBox or Kaggle. No software license is declared in this repository at present.
