# Predictive Customer Intelligence

**Survival Analysis, Retention & Customer Lifetime Value Modeling**  
**Status:** V1 design baseline; dataset-dependent decisions are provisional until M0 owner review.  
**Scope:** Local, reproducible portfolio research project.

## 1. Purpose

Subscription businesses need to understand customer retention and monetization before recently acquired cohorts have fully matured. This project studies how early customer history can be used to estimate future monetary value, and whether explicit modeling of the subscription lifecycle provides predictive or interpretive advantages over direct regression.

**Central question:** How accurately can we estimate the future economic value of subscription customers from their early behavior, and what can we learn by explicitly modeling retention and monetization?

The project follows **Understand → Model → Evaluate → Inform decisions**. V1 provides predictive evidence for business decisions; it does not claim to optimize growth, identify causal effects, or estimate profitability.

The intended outcome is a self-contained, publishable Data Science project demonstrating statistical modeling, analytical data modeling, temporal evaluation, and business interpretation. It should remain useful even if no optional extension is implemented. Predictive performance is an empirical result, not a guaranteed outcome.

## 2. Research questions

| ID | Question |
|---|---|
| RQ1 | What patterns of retention, renewal and monetization characterize customer cohorts? |
| RQ2 | How accurately can we predict time to first churn? |
| RQ3 | What does explicit modeling of retention and monetization add relative to direct prediction of future payments? |
| RQ4 | How does predictive performance change when the observation window increases from 30 to 60 days? |
| RQ5 | How reliably can individual predictions estimate aggregate cohort value before cohorts mature? |

## 3. Predictive specification

### 3.1 Provisional design

| Dimension | V1 working specification |
|---|---|
| Data source | KKBox Churn Prediction Challenge: transactions and membership records; subject to M0 go/no-go |
| Population | Newly paid customers identifiable within observed history; exact eligibility rules pending M0 |
| Prediction unit | Customer at a specified landmark |
| Business analysis unit | Customer and monthly acquisition cohort |
| Time origin | First identifiable paid subscription start, not necessarily registration date |
| Economic horizon H | 180 days from time origin; 90 days is a fallback if temporal feasibility is insufficient |
| Landmarks L | Days 30 and 60 from time origin |
| Economic target | Cumulative recorded payments within the first H days, including reactivations |
| Survival target | Time to first churn, with explicit censoring and ascertainment rules |
| Candidate churn definition | No valid renewal within 30 days after expiration; confirm exact boundary and event timing in M0/M1 |
| Features | Point-in-time transaction history and historically available membership attributes |
| Evaluation | Chronological training, validation and held-out test; rolling cutoffs where feasible |
| Principal use case | Early estimation of cohort monetary value |

These parameters are working choices, not facts established by the data. M0 must document the evidence supporting them or propose a bounded alternative. Changes require owner review.

### 3.2 Economic estimand

Let `a_i` denote customer i's acquisition time origin. Define `P_i(H)` as the sum of defensibly identified recorded payment amounts over the first H days after `a_i`, and `F_i(L)` as the information actually available at landmark L. The prediction of total value is:

```
V_hat_i(H | L) = P_i(L) + E[P_i(H) - P_i(L) | F_i(L)]
```

The model estimates the remaining payments, while the observed component is known. Adopt one explicit, non-overlapping convention for date boundaries, including the initial payment and same-day events, before constructing features and labels. Exact day/date semantics are an M1 contract informed by M0.

Use recorded payments as a proxy for monetary value (in dataset-native currency units; confirm currency and semantics). Do not equate this quantity with recognized revenue, verified cash receipts, contribution margin, profit, or unrestricted lifetime value. The term **CLV** refers here to payment-based, restricted-horizon customer value. If the records cannot support a defensible monetary target, revise the target or dataset before proceeding.

For cohort C, predicted mean value is the average of individual predicted total values over **all eligible original cohort members**. Also report aggregate total value where useful. Retain members who have already churned at a landmark; filtering to active members would change the estimand and bias cohort comparisons. Their future payment targets may be nonzero due to reactivation.

Landmark evaluation aligns customers by individual tenure. This is not identical to forecasting an entire calendar cohort as of a single calendar date; the latter is not a separate V1 modeling requirement.

### 3.3 Lifecycle and monetary semantics

Keep three concepts separate:

- Recorded monetary events: amounts and transaction dates, subject to audit of duplicates, cancellations and adjustments.
- Subscription entitlement: periods during which the service appears to be valid based on recorded expiration and transaction history.
- Subscription episodes: continuity under a specified churn/grace-period definition, which may include short gaps in entitlement.

Maintain distinct concepts for registration, first observed paid subscription and true paid acquisition. A washout interval can mitigate incomplete history but cannot prove true acquisition. If new paid customers are not defensibly identifiable, consider newly observed subscription episodes and revise the business question explicitly.

The lifecycle representation should distinguish active, grace-period, confirmed-churn and reactivated states. Separate the effective event date from the date the event becomes ascertainable: a churn defined retrospectively at expiration may be confirmed only after the grace period. A cancellation flag is not automatically a churn event. Same-day ordering, renewals, changes in plan, gaps and adjustments require explicit rules.

For survival prediction, use an appropriate at-risk population and time origin (including landmark conditioning if relevant); do not treat customers with known prior first churn as still at risk of that first event. Cohort-level payment evaluation nevertheless retains those customers. Handle unresolved grace-period cases explicitly rather than using retrospective event knowledge at prediction time.

### 3.4 Model families

Keep the initial comparison small:

| Family | Purpose |
|---|---|
| Historical baseline | Estimate future payments from historical customers/cohorts using only information available at fit time |
| Kaplan–Meier | Describe first-churn survival and provide a nonparametric reference |
| One covariate-based survival model | Cox proportional hazards or discrete-time hazard, selected according to data and assumptions |
| Direct payment regression | Predict remaining recorded payments at each landmark; a suitable simple supervised model, potentially LightGBM |
| Structured payment model | Combine retention/renewal and monetization where defensible; compare on the same economic target as direct regression |

A structured model is not assumed to outperform direct regression. Under a regular billing, no-reactivation simplification, expected payments may be expressed as a sum of survival/renewal probabilities times expected payment amounts at billing opportunities. Survival alone is not a payment probability: prepaid plans, variable billing cycles, changes of plan and reactivation break the simple constant-price formulation.

A general period-based alternative separates the probability of a payment event from the expected total amount conditional on a payment event. The exact formulation and treatment of adjustments depend on M0. Quantify the economic significance of payments after first churn. A first-episode-only model must not be presented as total customer value without accounting for or explicitly documenting the missing component. If a defensible structured comparison is not feasible within V1, document why, keep survival and direct monetary modeling as separate complementary analyses, and obtain owner approval for the revised scope.

## 4. Evaluation principles

- Chronological evaluation must simulate available knowledge at fit and prediction time. Training labels must be mature/ascertainable by the fitting date; features must be available by the prediction date. A temporal split on acquisition dates alone is insufficient.
- For a fixed-horizon payment label, absence of later transactions means zero payments only when the observation window is demonstrably complete. Incomplete follow-up must not become a zero label. Survival analysis must account for right censoring, uncertain historical entry and delayed event ascertainment.
- Establish a training/validation/test calendar before model comparison. Use validation for model selection, reserve held-out test for final assessment, and use at least two chronological evaluation cutoffs where feasible. Do not select models using final-test results.
- Use the same eligible evaluation customers and cohorts for the 30- and 60-day comparison, and a common target and evaluation population across monetary models. Evaluate both total value and the remaining-payment component; reduced error in total value at later landmarks partly reflects having less left to predict.
- Assess individual and aggregate performance separately; good individual ranking or average accuracy does not guarantee calibrated cohort estimates.
- Evaluate uncertainty/calibration appropriate to the estimand and report limitations. Basic uncertainty assessment is desirable; advanced predictive intervals and Bayesian models are optional.

Candidate metrics (final set to be frozen in the evaluation protocol):

| Level | Primary considerations / candidate metrics |
|---|---|
| Survival | Temporal calibration, time-dependent Brier score with censoring handled appropriately, concordance |
| Individual payment prediction | MAE, RMSE, signed mean error; optional rank/lift analysis |
| Cohort value | Error in mean and total predicted payments, signed bias, relative error when denominators permit |
| Early prediction | Paired comparison of landmark errors, including residual payment error and cohort-level bias |

Report the evaluation population, denominators, weighting, horizons and relevant uncertainty or temporal variability. Avoid overinterpreting a large customer count as evidence of broad temporal generalization. Segment error analysis should be purposeful, not an exhaustive search.

## 5. Scope

### Essential V1 capabilities

- Dataset feasibility and usage restrictions; reproducible analytical data foundation with SQL/dbt and integrity tests.
- Cohort analysis, lifecycle reconstruction and first-churn survival analysis.
- Historical baseline, at least one covariate-based survival model and direct restricted-horizon CLV regression.
- Structured CLV comparison if supported by the data; otherwise a justified, owner-approved scope adjustment.
- Early prediction and temporal evaluation at individual and cohort levels; business interpretation and publication-ready documentation.

### Explicitly deferred

Bayesian/hierarchical modeling and advanced uncertainty quantification; multi-state or recurrent-event survival; daily listening logs and engagement modeling; causal inference, uplift and experiments; growth optimization and acquisition/retention policies; unrestricted lifetime extrapolation and additional landmarks/horizons; dashboards, APIs, cloud deployment and advanced MLOps. Extensions are independent options, not a commitment to a linear roadmap.

V1 may discuss acquisition economics and retention applications, but it cannot infer profitable CAC thresholds, causal intervention effects, or optimal allocation policies without the relevant costs, interventions and identification assumptions.

## 6. Milestones and acceptance gates

Budget is **16–23 hours of effective owner work**, including review and analysis with Cursor assistance. This is a planning constraint, not a validated estimate or execution promise. If substantially exceeded, revisit scope before continuing.

| ID | Scope and deliverables | Acceptance gate | Budget |
|---|---|---|---|
| M0 — Dataset Feasibility | Inventory, targeted profiling, monetary/lifecycle feasibility, candidate population and temporal split, resource and license assessment | Owner can make an evidence-based go/no-go and approve or revise the design | 2–3 h |
| M1 — Analytical Data Foundation | Reproducible ingestion, SQL/dbt models, payment and lifecycle semantics, episode reconstruction, point-in-time datasets and tests | Data contracts and representative edge cases verified; features and labels have defensible temporal semantics | 4–5 h |
| M2 — Cohort & Retention Intelligence | Cohort acquisition, monetization, retention curves, Kaplan–Meier, historical payment baselines, reactivation analysis | Descriptive evidence supports the selected population and modeling assumptions | 2–3 h |
| M3 — Survival Modeling | Formal estimand, nonparametric reference, one covariate-based model, temporal discrimination/calibration and assumption checks | Out-of-sample survival predictions and limitations understood | 3–4 h |
| M4 — CLV Modeling | Historical baseline, direct regression, structured comparison if feasible, early individual/cohort predictions under common protocol | Comparable monetary predictions, with relative strengths and limitations documented | 3–5 h |
| M5 — Evaluation & Business Interpretation | Final benchmark, error/bias analysis, early-information assessment, economic interpretation and README | Reproducible, interpretable, publication-ready project without restricted data | 2–3 h |

M0 precedes M1; M1 precedes M2 and predictive modeling. M3 supplies the survival component for structured CLV, while direct CLV regression can be developed independently after the data and evaluation contracts are settled. M5 consolidates the evidence. Do not begin a subsequent milestone before review of the current gate.

## 7. Architecture and tooling

Prefer a local, lightweight, columnar architecture. Working stack:

- Python, uv (`pyproject.toml`, `uv.lock`), DuckDB, Parquet; SQL/dbt Core with dbt-duckdb from M1.
- pandas, NumPy, SciPy, scikit-learn, Matplotlib/Seaborn, Jupyter and pytest as needed.
- Candidate modeling libraries: lifelines or scikit-survival, and LightGBM if justified. Do not install multiple survival frameworks by default.

Pin a compatible environment when implementation starts. No Docker, MLflow, DVC, Airflow, Databricks, Kubernetes, Go or cloud services by default. No new tools without a concrete project requirement.

```text
KKBox source files (local, restricted)
  -> reproducible ingestion / raw Parquet representation
  -> DuckDB + dbt (staging -> intermediate -> marts)
  -> statistical ML + cohort analytics
  -> metrics, figures, reports
```

Separate monetary and lifecycle derivations. Do not collapse all same-day transactions simply because one record suffices for a subscription-state snapshot. Do not create a customer-day panel unless a selected method requires it. Materialization and sampling decisions should reflect actual resource requirements; if sampling, preserve entire customer histories.

### Logical analytical entities (not finalized schemas)

| Entity | Intended grain |
|---|---|
| Members | One record per customer, subject to uniqueness audit |
| Transactions | One normalized source row, with provenance |
| Payment events | One defensibly identifiable monetary event |
| Subscription episodes | One episode of a customer |
| Customers | One eligible customer |
| Customer landmarks / CLV dataset | One customer and prediction landmark |
| Survival dataset | Determined by the survival estimand and chosen model |
| Cohort metrics | One cohort and observation age (plus explicitly defined segmentation, if any) |

### Repository target structure

Repository name: `predictive-customer-intelligence`. Use English for code, documentation and reports.

```text
README.md
pyproject.toml
uv.lock
.gitignore
configs/
data/                       # raw/interim/processed; ignored
dbt/
  dbt_project.yml
  models/{staging,intermediate,marts}/
  macros/
  tests/
src/customer_intelligence/{data,survival,clv,evaluation}/
notebooks/
scripts/
tests/
artifacts/
docs/
  project_design.md
  m0_dataset_feasibility.md
  data_dictionary.md
  evaluation_protocol.md
  milestone_reports/
```

This is a target layout, not a requirement to scaffold empty modules in M0. Use reusable, tested code for pipeline logic and notebooks for exploration and communication. Store configuration and reproducibility instructions alongside code. Keep original and customer-level derived data, local databases, caches, credentials and potentially restricted artifacts out of Git. Publish only outputs permitted by dataset terms; aggregate results also require license review.

## 8. Definition of done

- [ ] Data provenance and publication restrictions documented and compatible with the intended deliverable.
- [ ] Reproducible analytical model, explicit grain and lifecycle/payment semantics, integrity tests.
- [ ] Population, landmarks, targets, censoring and feature/label availability rules documented and verified.
- [ ] Cohort analysis and nonparametric survival estimates; at least one covariate-based survival model evaluated out of sample.
- [ ] Historical CLV baseline and direct monetary model; structured comparison or approved evidence-based justification for omitting it.
- [ ] Temporal individual and aggregate evaluation, including comparison of early predictions and a held-out test.
- [ ] Error analysis, economic interpretation, limitations and reproducible experiments.
- [ ] README with substantive results and figures, and publishable code without restricted data.

No minimum predictive score is imposed. A rigorous negative result is acceptable. The project must not depend on a future extension to be coherent.

## 9. Working agreement and scope control

The owner defines and approves methodological decisions with a technical collaborator; Cursor implements bounded tasks, documents evidence, and proposes alternatives rather than silently changing the design. Each milestone report should distinguish facts, assumptions, limitations, unresolved risks, deviations and recommended decisions, with commands and artifact references sufficient for review.

Do not commit or push. Do not proceed to a subsequent milestone or expand scope without owner approval. Do not add models or tools solely for portfolio breadth. Preserve the final test for assessment, avoid exhaustive EDA and unnecessary documentation, and revisit scope if a milestone becomes disproportionately expensive. Portfolio work must not displace job applications.

## 10. Pending decisions at M0 entry

| Decision | Status |
|---|---|
| KKBox access and public portfolio compatibility | Unverified; hard gate for publication |
| Source coverage, file overlap and actual resource cost | Unverified |
| Payment event semantics and currency | Unverified |
| Acquisition eligibility and historical completeness | Provisional |
| 180-day horizon, 30/60-day landmarks, monthly cohorts | Provisional |
| Churn event/confirmation boundaries and episode reconstruction | Candidate definition; requires audit |
| Reactivation materiality and structured monetization approach | Open |
| Specific survival model, regression estimator and final metric set | Deferred to M2–M4; evaluation contract must precede model comparison |

See `m0_dataset_feasibility.md` for the bounded feasibility protocol. Do not treat public documentation as a substitute for empirical verification.
