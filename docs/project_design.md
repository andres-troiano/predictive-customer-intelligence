# Predictive Customer Intelligence

**Survival Analysis, Retention & Customer Lifetime Value Modeling**  
**Status:** M0 approved; KKBox is the selected dataset for V1 educational research. Public release is subject to content review under Section 10.2.  
**Scope:** Independent, reproducible educational and methodological research project.

## 1. Purpose

Subscription businesses need to understand customer retention and monetization before recently acquired cohorts have fully matured. This project studies how early customer history can be used to estimate future monetary value, and whether explicit modeling of the subscription lifecycle provides predictive or interpretive advantages over direct regression.

**Central question:** How accurately can we estimate the future economic value of subscription customers from their early behavior, and what can we learn by explicitly modeling retention and monetization?

The project follows **Understand → Model → Evaluate → Inform decisions**. V1 provides predictive evidence for business decisions; it does not claim to optimize growth, identify causal effects, or estimate profitability.

The intended outcome is a self-contained educational Data Science project demonstrating statistical modeling, analytical data modeling, temporal evaluation, and business interpretation, suitable for publication under the dataset-use and content-review policy in Section 10.2. It should remain useful even if no optional extension is implemented. Predictive performance is an empirical result, not a guaranteed outcome.

## 2. Research questions

| ID | Question |
|---|---|
| RQ1 | What patterns of retention, renewal and monetization characterize customer cohorts? |
| RQ2 | How accurately can we predict time to first churn? |
| RQ3 | What does explicit modeling of retention and monetization add relative to direct prediction of future payments? |
| RQ4 | How does predictive performance change when the observation window increases from 30 to 60 days? |
| RQ5 | How reliably can individual predictions estimate aggregate cohort value before cohorts mature? |

## 3. Predictive specification

### 3.1 Post-M0 design decisions

| Dimension | V1 working specification |
|---|---|
| Data source | KKBox Churn Prediction Challenge: `transactions.csv`, `transactions_v2.csv`, `members_v3.csv`; no listening logs |
| Population | Population C: registration date within observed coverage, first observed eligible payment on or after registration; not proven true paid acquisition |
| Prediction unit | Customer at a specified landmark |
| Business analysis unit | Customer and monthly acquisition cohort |
| Time origin | Date of first observed eligible payment, not registration date |
| Economic horizon H | 180 days from time origin; H90 remains a contingency requiring owner approval |
| Landmarks L | Days 30 and 60 from time origin |
| Economic target | Cumulative recorded eligible payments (NTD) within the first H days, including reactivations |
| Survival target | Time to first effective churn; primary evaluation horizon H150 from acquisition, subject to M3 estimand specification |
| Churn definition | No valid renewal within 30 days after expiration; effective event at expiration, confirmed after grace; exact boundaries frozen in M1 |
| Features | Point-in-time transaction history and registration date only among membership attributes; exclude undated demographics and registration channel |
| Evaluation | One chronological train/validation/test protocol (Section 4.1), with March 2017 coverage sensitivity |
| Principal use case | Early estimation of cohort monetary value |

These decisions follow the M0 report and targeted feasibility review. Exact event semantics, feature/label boundaries and data-quality rules remain M1 contracts; survival estimand details remain for M3. Changes to approved scope or the calendar require owner review.

### 3.2 Economic estimand

Let `a_i` denote customer i's acquisition time origin. Define `P_i(H)` as the sum of defensibly identified recorded payment amounts over the first H days after `a_i`, and `F_i(L)` as the information actually available at landmark L. The prediction of total value is:

```
V_hat_i(H | L) = P_i(L) + E[P_i(H) - P_i(L) | F_i(L)]
```

The model estimates the remaining payments, while the observed component is known. Adopt one explicit, non-overlapping convention for date boundaries, including the initial payment and same-day events, before constructing features and labels. Exact day/date semantics are an M1 contract informed by M0.

Use recorded payments as a proxy for monetary value (in NTD; eligibility contract below). Do not equate this quantity with recognized revenue, verified cash receipts, contribution margin, profit, or unrestricted lifetime value. The term **CLV** refers here to payment-based, restricted-horizon customer value. If the records cannot support a defensible monetary target, revise the target or dataset before proceeding.

For cohort C, predicted mean value is the average of individual predicted total values over **all eligible original cohort members**. Also report aggregate total value where useful. Retain members who have already churned at a landmark; filtering to active members would change the estimand and bias cohort comparisons. Their future payment targets may be nonzero due to reactivation.

Landmark evaluation aligns customers by individual tenure. This is not identical to forecasting an entire calendar cohort as of a single calendar date; the latter is not a separate V1 modeling requirement.

### 3.3 Lifecycle and monetary semantics

Keep three concepts separate:

- Recorded monetary events: amounts and transaction dates, subject to audit of duplicates, cancellations and adjustments.
- Subscription entitlement: periods during which the service appears to be valid based on recorded expiration and transaction history.
- Subscription episodes: continuity under a specified churn/grace-period definition, which may include short gaps in entitlement.

Maintain distinct concepts for registration, first observed paid subscription and true paid acquisition. Population C reduces historical-entry ambiguity but does not prove true acquisition or represent all KKBox customers. Establish the first eligible payment across the full available history before testing registration eligibility; do not discard pre-registration payments to manufacture eligibility. An episode-based fallback requires owner approval.

The lifecycle representation should distinguish active, grace-period, confirmed-churn and reactivated states. Separate the effective event date from the date the event becomes ascertainable: a churn defined retrospectively at expiration may be confirmed only after the grace period. A cancellation flag is not automatically a churn event. Same-day ordering, renewals, changes in plan, gaps and adjustments require explicit rules.

For survival prediction, use an appropriate at-risk population and time origin (including landmark conditioning if relevant); do not treat customers with known prior first churn as still at risk of that first event. Cohort-level payment evaluation nevertheless retains those customers. Handle unresolved grace-period cases explicitly rather than using retrospective event knowledge at prediction time.

### 3.3.1 Source and payment contract (M1.A)

- Preserve immutable local source files and row provenance. Combine both transaction versions with `UNION ALL`; the later file includes earlier historical records. Do not assume a March-only append. Reconcile source counts and verify the absence of cross-file exact overlap on the pinned inputs.
- Deduplicate exact original payloads within each source file, retaining provenance or a reproducible mapping to original rows. Preserve distinct same-day payloads for payments. Do not treat a deterministic row order as actual intra-day chronology.
- Eligible payment: `actual_amount_paid > 0 AND is_cancel = 0` after deduplication. Exclude cancellations and zero amounts from payment sums but retain valid records for lifecycle reconstruction. Quarantine unexpected negative amounts for review rather than silently interpreting them as refunds.
- Invalid expiration dates must not automatically invalidate monetary events; use separate lifecycle quality flags and explicit exclusion/quarantine rules. Payment candidates are a proxy, not verified cash receipts.
- Population C requires a matched registration date in the observed coverage and first eligible payment on or after registration. Exclude missing or inconsistent registration from C with documented counts. Verify membership key uniqueness before joins.

### 3.3.2 Survival and landmark contracts (M1.B/M1.C, M3)

Separate effective event time, ascertainment time, administrative censoring and data-quality exclusions. Incomplete grace is not evidence of event-free survival through the end of the grace window; define the censoring time consistent with the effective-event estimand and the information cutoff. Do not use post-cutoff records to reconstruct a historical feature or risk-set membership.

For the initial landmark survival comparison, restrict eligibility to customers observably active and in their first episode at the landmark. Exclude unresolved grace cases from this particular risk set using only contemporaneous information; do not remove them from monetary evaluation. Specify handling of ambiguous or invalid states and quantify exclusions. M3 must formalize the conditional estimand, time scale and censoring rules before fitting. H150 from acquisition (not 150 days after the landmark) allows a 30-day ascertainment window within H180; at L30/L60 the corresponding remaining horizons are 120/90 days. Any extension to H180 survival evaluation needs an explicit censoring-aware protocol.

### 3.4 Model families

Keep the initial comparison small:

| Family | Purpose |
|---|---|
| Historical baseline | Estimate future payments from historical customers/cohorts using only information available at fit time |
| Kaplan–Meier | Describe first-churn survival and provide a nonparametric reference |
| One covariate-based survival model | Cox proportional hazards or discrete-time hazard, selected according to data and assumptions |
| Direct payment regression | Predict remaining recorded payments at each landmark; a suitable simple supervised model, potentially LightGBM |
| Structured payment model | Bounded first-episode renewal comparator for observably active first-episode customers on a 30-day plan at each landmark; compare with baseline and direct model on the same subset |

A structured model is not assumed to outperform direct regression. Under a regular billing, no-reactivation simplification, expected payments may be expressed as a sum of survival/renewal probabilities times expected payment amounts at billing opportunities. Survival alone is not a payment probability: prepaid plans, variable billing cycles, changes of plan and reactivation break the simple constant-price formulation.

Direct remaining-payment regression is the primary monetary model for all of Population C. Retain the structured model as a bounded scientific comparison, not a requirement to model all plan types or state transitions. Define its subset solely from information observable at each landmark; do not select customers by future renewals, plan changes or reactivation. Compare historical baseline, direct regression and structured predictions on identical eligible customers against the same total remaining-payment target at that landmark. Subsets can differ across landmarks; do not interpret changes in their composition as paired improvements. Report the full-population direct-model results separately.

The structured model approximates renewal/payment opportunities given the observed monthly plan and first-episode survival; survival is not itself a payment probability. Explicitly specify how renewal opportunities, price and payment timing are approximated. Quantify omitted post-churn payments, plan changes and other specification errors using remaining-value denominators by landmark, and distinguish the first-episode estimand from total customer value. No explicit reactivation or future plan-transition model is required. If the bounded comparison is not defensible, document the evidence and obtain owner approval to omit it.

## 4. Evaluation principles

- Chronological evaluation must simulate available knowledge at fit and prediction time. Training labels must be mature/ascertainable by the fitting date; features must be available by the prediction date. A temporal split on acquisition dates alone is insufficient.
- For a fixed-horizon payment label, absence of later transactions means zero payments only when the observation window is demonstrably complete. Incomplete follow-up must not become a zero label. Survival analysis must account for right censoring, uncertain historical entry and delayed event ascertainment.
- Establish a training/validation/test calendar before model comparison. Use validation for model selection, reserve held-out test for final assessment, and use the single frozen chronological protocol below; additional folds are not required. Do not select models using final-test results.
- Use the same eligible evaluation customers and cohorts for the 30- and 60-day comparison, and a common target and evaluation population across monetary models. Evaluate both total value and the remaining-payment component; reduced error in total value at later landmarks partly reflects having less left to predict.
- Assess individual and aggregate performance separately; good individual ranking or average accuracy does not guarantee calibrated cohort estimates.
- Evaluate uncertainty/calibration appropriate to the estimand and report limitations. Basic uncertainty assessment is desirable; advanced predictive intervals and Bayesian models are optional.

### 4.1 Frozen payment evaluation calendar

Use inclusive acquisition date windows and a provisional administrative observation end of 2017-03-31. A payment label is mature only once the full H180 interval is observable. M1 must freeze the precise within-day boundary and availability convention before constructing features and labels.

| Stage | Calendar |
|---|---|
| Initial training acquisitions | 2015-01-01 to 2015-04-30 |
| Latest initial training label maturity | 2015-10-27 |
| Initial model fit | 2015-11-01 |
| Validation acquisitions | 2015-11-01 to 2015-12-31 |
| Latest validation label maturity | 2016-06-28 |
| Model selection and final refit | 2016-07-01 |
| Final refit population | Initial training plus validation only |
| Held-out test acquisitions | 2016-07-01 to 2016-09-30 |
| Latest held-out payment label maturity | 2017-03-29 |

Keep intervening acquisition windows unused in the primary protocol. Freeze model selection before final test evaluation. No overlapping customers across initial train, validation and test; final refit deliberately includes validation. All training/validation outcomes must be available at their respective fit/selection dates. All held-out predictions must occur after final refit. Use identical original held-out customers at L30 and L60 for full-population monetary comparisons. Recompute partition counts after final source normalization. Report per-cohort metrics and a prespecified July–August test sensitivity (excluding September) if March completeness is uncertain; do not choose the primary test based on scores. Diagnose final-month coverage during M1.

Survival labels require their own as-of ascertainment and censoring contract. Payment maturity alone does not establish survival outcome maturity. H150 plus the 30-day grace interval fits the primary calendar; use the same calendar cutoffs, with the survival-specific risk set and explicit event/censoring rules. Do not require artificial multiple chronological folds.

### 4.2 Candidate metrics

Final set to be frozen in the evaluation protocol:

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
- Bounded monthly-plan structured CLV comparison as specified in Section 3.4; otherwise a justified, owner-approved scope adjustment.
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

M0 precedes M1; M1 precedes M2 and predictive modeling. M1 is staged for review without adding new milestones:

- M1.A — Source normalization and payment events: ingestion, dbt staging, provenance, within-file deduplication, payment contract and Population C.
- M1.B — Subscription lifecycle: entitlement, episodes, renewals, cancellation, churn, reactivation, ambiguity and censoring rules.
- M1.C — Point-in-time analytical datasets: landmark features, labels, risk sets, cohorts, temporal partitions and leakage tests.

Review each stage before starting the next. M3 supplies the survival component for structured CLV, while direct CLV regression can be developed independently after the data and evaluation contracts are settled. M5 consolidates the evidence. Do not begin a subsequent milestone before review of the current gate.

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

This is a target layout, not a requirement to scaffold empty modules in M0. Use reusable, tested code for pipeline logic and notebooks for exploration and communication. Store configuration and reproducibility instructions alongside code. Keep original and customer-level derived data, local databases, caches, credentials and potentially restricted artifacts out of Git. Apply a conservative publication policy to all repository content, including documentation, notebook outputs, dbt build artifacts, trained models and Git history. See Section 10.2.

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

## 10. M0 closure and remaining decisions

M0 is approved for V1 development. The historical M0 report and targeted review remain evidence for the decisions in this specification; they are not replacements for the final M1 contracts. Implementation may proceed following owner approval of the relevant stage. Public release is subject to the content-review policy in Section 10.2.

### 10.1 Items carried into M1–M4

| Decision / issue | Status |
|---|---|
| Dataset, Population C, payment contract, H180, L30/L60, monthly cohorts | Adopted as V1 design |
| Source combination and membership feature policy | Adopted; verify on pinned source files |
| Chronological payment protocol | Adopted; verify counts and coverage after normalization |
| Lifecycle reconstruction and exact censoring/availability boundaries | M1.B/M1.C; explicitly resolve same-day ambiguity and invalid expiration handling |
| Lifecycle sample discrepancies between M0 reports | Reconcile sample selection and logic before interpreting changes; no new standalone M0 audit required |
| Reactivation economics | Recompute by landmark and observable state using final contracts, including remaining-payment denominators; observed frequencies are not censoring-adjusted probabilities |
| Structured CLV | Bounded monthly-plan comparator; no multi-state expansion |
| Survival model and estimand details, regression estimator, final metrics | M2–M4; freeze evaluation rules before model comparison |
| External publication of empirical results | Non-identifying aggregate findings are publication candidates, subject to owner content review and applicable competition terms; individual clearance is not a project prerequisite |

### 10.2 Dataset use, Git and publication policy

Official source: [KKBox competition rules](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules), Sections 7 and 8. This is an independent educational and methodological research project. The rules support educational/research use after acceptance and public sharing of code subject to applicable conditions. Redistribution of Competition Data is restricted. The project treats publication of non-identifying aggregate research findings as consistent with its educational purpose, subject to content review and the applicable terms. Individual written clearance is not a project prerequisite. This is a project policy and interpretation, not a legal determination or an authorization from Kaggle or KKBox.

- **Candidates for version control and public release:** original code, dependency manifests and lockfiles, generic configuration, synthetic fixtures, methodological documentation, reproduction instructions, milestone reports, and selected non-identifying aggregate statistics, metrics, tables and figures. Review actual content before committing or publishing. Do not release aggregates that reveal individual records, permit reconstruction of restricted data, or disclose unusually small or identifying groups. Respect applicable third-party rights. Any software license must exclude the dataset and material not covered by that license.
- **Local only:** raw data, customer-level derived datasets, identifiers (including hashed identifiers), row-level traces, individual features, labels and predictions, local databases, credentials, and any outputs containing these materials. Do not rely on a private remote repository as authorization to transfer restricted content.
- **Excluded by default:** generated artifacts, serialized trained models, notebook outputs, logs, dbt build outputs and temporary files. Selectively allowlist reviewed aggregate artifacts only when they have a clear documentation or communication purpose. Keep trained models local as a precaution under the current scope.
- Use local processing; do not send restricted records to external model prompts, services or telemetry. Reproduction requires each user to obtain data independently through the official Kaggle process and accept the applicable rules. Include a dataset and usage policy in the README that distinguishes the educational purpose, the dataset terms, and the repository's software license. Do not imply affiliation with or endorsement by KKBox or Kaggle.
- Keep private governance notes under `docs/local/` untracked. Milestone reports under `docs/milestone_reports/` are eligible for version control after content review. Ignore generated outputs by default. Audit tracked, staged, untracked and ignored paths as needed, and review the staged diff before committing. `.gitignore` does not untrack existing files or remove history. Cursor must never stage, commit, push or rewrite history on the owner's behalf.
- The owner approves the contents and licensing of the public release. If a specific proposed use raises unresolved questions under the competition terms, keep the affected content local and seek clarification where warranted; do not block the entire project on an individual clearance request.

See `m0_dataset_feasibility.md` for the original protocol and the M0 milestone reports for historical evidence. Preserve the historical reports unchanged; they may be versioned after content review under the current policy. Their previous publication recommendations reflect the policy at the time of the audit.
