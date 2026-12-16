# Predictive Customer Intelligence

Subscription businesses often need early estimates of retention and future customer payments before newly acquired cohorts have fully matured. This repository is an applied research project in Product Data Science and predictive modeling: it reconstructs subscription lifecycles from KKBox transaction records, describes first-episode churn and reactivation, and builds landmark-conditional discrete-time survival models for time to first effective churn. Restricted-horizon prediction of remaining recorded payment amounts and final out-of-time evaluation are specified but not yet complete.

The analysis uses the [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) transaction and membership files (acquired independently; not redistributed here). Cancellation, expiration, and confirmed churn are treated as distinct concepts. Listening logs are out of scope.

## Research questions

- How does first-episode churn risk evolve over early subscription tenure?
- How much predictive information is contained in early billing timing and transaction history?
- Can customers with elevated churn risk be identified before the end of a 150-day evaluation horizon?
- How reliable are the resulting survival probabilities for downstream use?
- What do retention, reactivation, and calibration patterns imply for estimating remaining recorded payments?

## Key findings (development analysis)

Unless noted, descriptive results use development acquisitions only ($N=115{,}339$; held-out excluded). Acquisition-anchored Kaplan–Meier uses $N=115{,}338$ after excluding one unresolved acquisition-anchor history.

- About **71%** remain free of confirmed first effective churn through acquisition age 150 ($\widehat S(150)\approx 0.71$).
- Churn concentrates near **30-day billing boundaries**; grouped interval hazard in acquisition ages $[30,45)$ is about **0.126**.
- Among customers with H150-confirmed first churn, about **33%** reactivate within H180 follow-up.
- Landmark-conditional logistic models improve Mean Daily Brier score over a train-only Kaplan–Meier benchmark; customer history adds further gains beyond subscription timing alone.
- The fullest model captures about **45%** (L30) and **51%** (L60) of H150 churn events among the highest-risk 20% of validation risk-set customers.
- Aggregate calibration can look modest while **local** probability errors remain large—absolute survival estimates are not yet reliable enough for naive economic plug-in use.

## Analytical approach

1. Ingest and quality-check competition transactions and membership records (DuckDB + dbt).
2. Define a registration-aligned paid-acquisition population and a recorded eligible-payment contract.
3. Reconstruct entitlement, subscription episodes, effective churn, grace-period confirmation, and reactivation.
4. Build point-in-time landmarks at 30 and 60 days after acquisition with leakage-safe features.
5. Evaluate under chronological acquisition partitions and historical observation cutoffs.
6. Benchmark with landmark-conditional Kaplan–Meier and fit nested discrete-time logistic hazards (timing-only vs full history).
7. Assess discrimination, calibration, risk concentration, and paired customer-level uncertainty.

Billing-aligned event mass and valid day-zero churn at landmarks motivate **discrete-time** daily hazards rather than encodings that drop boundary days. Implementation uses Python (NumPy, SciPy, scikit-learn), SQL on DuckDB via dbt, and [`uv`](https://docs.astral.sh/uv/) for environments.

## Selected predictive results

Corrected L-BFGS-B validation results among inclusive-active first-episode risk sets (observation cutoffs 2015-11-01 for training and 2016-07-01 for validation). Mean Daily Brier averages daily squared errors between predicted and observed survival over the residual H150 grid; **lower is better**. Risk capture is the share of H150 churn events falling in the highest-risk targeting fraction.

| Metric | 30 days after acquisition | 60 days after acquisition |
|---|---:|---:|
| Validation customers (usable risk set) | 62,973 | 55,224 |
| Kaplan–Meier Mean Daily Brier | 0.156 | 0.102 |
| Logistic Temporal Mean Daily Brier | 0.138 | 0.100 |
| Logistic Full Mean Daily Brier | **0.128** | **0.092** |
| Full Brier skill vs Kaplan–Meier | 0.181 | 0.100 |
| Full H150 ROC AUC | 0.781 | 0.793 |
| Full risk capture @ highest-risk 20% | 0.445 | 0.507 |

Raw scores at the two landmarks are **not** directly comparable: residual grids, risk sets, and event timing differ. These are **development validation** results (validation also informed regularization selection). Final refit and held-out evaluation remain pending. Aggregate survival gaps for the Full model are relatively small, but expected calibration error and subgroup errors remain large—use probabilities cautiously for customer-value calculations. No causal retention, revenue, ROI, or intervention effects are claimed.

## Selected visualizations

![Acquisition-anchored Kaplan–Meier first-churn survival through day 150 for training, validation, and pooled development cohorts, showing stepped declines near billing-cycle boundaries.](docs/figures/acquisition_anchored_km_h150.png)

*First-episode churn survival from acquisition. Steps near 30-day multiples show billing-aligned churn concentration; pooled survival at day 150 is about 0.71.*

![Cumulative gains for H150 churn events at the 30-day landmark: fraction of events captured versus population fraction targeted by predicted risk for Logistic Temporal and Logistic Full, versus random targeting.](docs/figures/risk_capture_h150_l30.png)

*Risk concentration at the 30-day landmark. Targeting the highest-risk fifth of the validation risk set captures about 45% of H150 first-churn events under the Full model (predictive ranking only—not treatment uplift).*

## Numerical reliability

An independent convergence investigation found that an earlier sparse logistic hazard fit had not reached an accurate stationary point of the intended L2-regularized objective (notably through a redundant constant feature interacting with an unpenalized intercept). The corrected estimator re-optimizes the same scientific design with L-BFGS-B under a reduced parameterization and verifies first-order stationarity. Improved optimization changed some probability estimates and aggregate calibration diagnostics but **did not remove** local calibration failures. Details: [Numerical Optimization and Convergence Diagnostics](docs/appendices/numerical_optimization.md).

## Documentation

### Methodology

| Document | Contents |
|---|---|
| [Data Sources and Analytical Population](docs/methodology/data_and_population.md) | Dataset scope, payment rules, analytical population |
| [Subscription Lifecycle Reconstruction](docs/methodology/subscription_lifecycle.md) | Entitlement, episodes, churn, grace, point-in-time rules |
| [Temporal Evaluation Protocol](docs/methodology/evaluation_protocol.md) | Partitions, landmarks, estimands, metrics, leakage rules |
| [Discrete-Time Survival Modeling](docs/methodology/survival_modeling.md) | Hazard specification, likelihood, preprocessing, optimization |

### Research

| Document | Contents |
|---|---|
| [Customer Retention, Renewal Timing and Reactivation](docs/research/retention_analysis.md) | Descriptive cohort, KM, timing, reactivation, payments |
| [Predicting Subscription Churn with Discrete-Time Survival Models](docs/research/survival_results.md) | Corrected validation performance, calibration, uncertainty |

### Appendices and reproducibility

| Document | Contents |
|---|---|
| [Analytical Data Dictionary](docs/appendices/data_dictionary.md) | Entities, predictors, outcomes |
| [Numerical Optimization and Convergence Diagnostics](docs/appendices/numerical_optimization.md) | Optimization case study and original-vs-corrected contrast |
| [Reproducing the Analysis](docs/reproducibility.md) | Environment, data access, pipeline commands, status |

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

The corrected survival pipeline does **not** require historical SAGA artifacts. Licensed competition data must be acquired independently; customer-level tables and fitted models stay local and unpublished. Full external clean-clone reproduction has not yet been independently verified. See [Reproducing the Analysis](docs/reproducibility.md).

## Scope and limitations

- Transaction and membership data only (no listening logs).
- Finite observation window and calendar-day resolution with deterministic same-day ordering.
- Chronological composition shift between training and validation acquisitions.
- Remaining local probability miscalibration.
- First-episode survival is not total customer value under reactivation and plan change.
- Monetary modeling and held-out evaluation are still pending.

## Dataset attribution

Source data: [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) on Kaggle. Competition Data remain subject to Kaggle/competition rules and are not redistributed with this repository. This project is independent research and is not affiliated with or endorsed by KKBox or Kaggle. No separate software license is declared in this repository at present.
