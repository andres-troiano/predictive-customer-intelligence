# M0 — Dataset Feasibility

**Project:** Predictive Customer Intelligence  
**Status:** Pre-execution protocol; no empirical findings are implied.  
**Parent design:** `docs/project_design.md`  
**Owner-work budget:** 2–3 hours, orientative; stop and report if material additional investigation is needed.

## 1. Objective and boundaries

Determine whether the KKBox dataset can support a defensible, restricted-horizon customer value and first-churn study with early prediction at days 30 and 60, monthly cohorts, and chronological evaluation. The initial economic horizon is 180 days from first identifiable paid subscription; 90 days is a fallback.

M0 is a targeted feasibility audit, not a full EDA or production data pipeline. It must establish enough evidence to recommend a go/no-go and to identify the rules and risks M1 must resolve. It does not finalize the lifecycle algorithm or train models.

**In scope:** transactions and members, source provenance, local resource feasibility, structural/monetary profiling, acquisition candidates, provisional subscription histories, reactivation materiality, and concrete temporal evaluation feasibility.

**Out of scope:** daily listening logs, competition-label modeling, full dbt implementation, final analytical marts, model training, extensive feature engineering, dashboards, advanced statistical models, experimentation, and publication of restricted data. Use the original competition labels only if a small targeted check becomes justified and approved; they are not the V1 target.

## 2. Source access and execution constraints

Primary candidate: [KKBox Churn Prediction Challenge — Kaggle data](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data). Consult official competition rules and file documentation first. Useful methodological references (not authority for dataset usage rights):

- [Time-to-Event Prediction with Neural Networks and Cox Regression](https://jmlr.org/papers/v20/18-424.html).
- [pycox](https://github.com/havakv/pycox), including its KKBox preparation code and documentation.
- [Databricks — Survival Analysis, Data Preparation](https://www.databricks.com/notebooks/survival_analysis/survival_analysis_01_data_prep.html).

Use only legitimately accessible files. Do not bypass account, license or competition-rule acceptance requirements. If user authorization or credentials are needed, report the exact manual step; never request credentials in chat or store tokens in the repo. Do not substitute synthetic data or a preprocessed dataset as if it were the raw source.

A limited initial repository setup and minimal reproducible audit scripts/SQL are permitted. Use Python/uv and DuckDB/Parquet where justified. Do not scaffold the entire target architecture or install modeling frameworks for M0. Keep raw and derived row-level data, databases, credentials and restricted artifacts local and Git-ignored. Do not commit or push. Do not upload data to external services.

Use full transaction/member data for aggregate diagnostics if practical. If a subset is needed, sample deterministically by customer identifier and retain all available rows for selected customers across relevant source files. Report sampling frame, method, seed/hash and population coverage. Never sample individual transactions for lifecycle analysis.

## 3. Audit work packages

### M0.1 — Access, provenance and coverage

Inventory available file versions, official source locations, documentation and terms. The previously discussed coverage of roughly January 2015 to March 2017 is a hypothesis to verify, not an assumption to hard-code.

For each relevant source file, capture filename/version, size (compressed and uncompressed when available), checksum or other reproducible identifier, schema, row count, actual date range and role. Identify overlap, exact duplication or gaps between competition releases; do not assume concatenation is correct. Preserve provenance during inspection.

Document monthly transaction volumes, distinct customers and any discontinuities by source. Distinguish the latest observed event date from the last date of trustworthy complete coverage. Identify evidence for the start and end of complete observation; if unknown, label that uncertainty.

Verify whether intended use (local portfolio research, public code, aggregate metrics/figures) is permitted, and whether redistribution or derivative artifacts are restricted. Cite the relevant rule text/URL and access date. If terms are unavailable or ambiguous, mark the publication gate unresolved rather than granting permission by inference. Local auditing may proceed only when access and use are authorized.

**Output:** source inventory, coverage assessment, file-combination recommendation and license/access status (`verified`, `restricted`, or `unresolved`).

### M0.2 — Structural and monetary integrity

Profile transactions and members. Use counts, rates, distributions and representative cases rather than exhaustive EDA.

| Area | Required diagnostics |
|---|---|
| Grain and identity | Row counts, distinct customer counts, rows per customer, member-key duplicates, transaction/member join cardinality and unmatched counts |
| Completeness | Null/invalid key fields, parse failures, missing dates/amounts/flags, date ranges and inconsistent expiration/transaction dates |
| Duplicate and ordering issues | Exact duplicate rows within/across files, multiple distinct transactions per customer/day, ties that lack reliable order |
| Billing plans | Duration, list price, amount paid, payment method, auto-renewal; distributions and monetary concentration by relevant plan categories |
| Monetary events | Positive, zero and negative amounts (if present); amounts on cancellations; mismatches with plan price; possible adjustments/refunds and repeated amounts |
| Subscription changes | Cancellation frequency, changes to expiration, early/late renewals and same-day sequences |
| Historical availability | Which membership fields plausibly existed at prediction time and which appear to be undated snapshots |

Do not treat anomalous-looking rows as confirmed errors without evidence. Do not assume every positive amount is a distinct cash receipt or every cancellation reverses a payment. Distinguish source facts from provisional semantic interpretations. Preserve raw records; any alternative deduplication or payment eligibility rules used for diagnostics must be explicit and reversible.

Compare plausible monetary counting rules where ambiguities are material (e.g., source-row sums versus exact-duplicate handling and cancellation treatment), without declaring one correct merely because totals look plausible. Report the magnitude of unresolved discrepancies. Confirm currency if documented; otherwise use dataset-native units.

**Output:** structural profile, monetary semantics risks, candidate rules and evidence of their materiality; fields proposed for inclusion/exclusion based on historical availability.

### M0.3 — Acquisition and cohort feasibility

Compare three provisional populations using the same documented payment-candidate definition:

| Candidate | Definition |
|---|---|
| A | First observed qualifying paid subscription per customer |
| B | First observed qualifying paid subscription after an initial washout, with earlier available history checked |
| C (preferred) | First observed qualifying paid subscription for a customer registered during reliable observation, with registration and observed history consistent with new paid acquisition |

The first paid subscription may not coincide with registration. Do not automatically exclude a legitimate delay between registration and conversion. Define any washout or consistency filters as provisional, report their rationale and test material alternatives only where needed for a decision. Do not count a customer's earlier payment as absent merely because it lies outside the chosen cohort-selection window.

For each candidate report total eligible customers, monthly cohort counts, registration-to-first-payment lag where observable, exclusion reasons and composition differences (e.g., billing plan and payment characteristics). Distinguish first observed payment from true acquisition. Quantify the extent of ambiguous or missing acquisition evidence.

**Output:** population comparison, recommended working acquisition definition and its limitations. If new customer acquisition cannot be established defensibly, propose an episode-based fallback and explicitly revise the intended estimand and business language; do not silently substitute it.

### M0.4 — Subscription lifecycle feasibility

Build only a provisional, inspectable reconstruction adequate to evaluate feasibility. Retain original transaction sequences and source provenance; do not claim authoritative ordering where the data cannot establish it.

Inspect representative histories for regular renewal, advance renewal, delayed renewal, cancellation/expiration adjustments, ambiguous same-day events, apparent first churn, reactivation, prepaid plans and end-of-observation cases. Use small local traces; report de-identified or synthetic illustrations in shareable documentation only if allowed.

Working candidate: first churn occurs when no valid renewal occurs within a 30-day period after expiration. Distinguish entitlement gaps from episode termination, and expiration/effective churn time from confirmation time. State inclusive/exclusive date boundaries used for the provisional audit. A short gap may remain in the same episode; a return after a confirmed churn begins a new episode. Mark incomplete grace-period follow-up as unresolved/right-censored as appropriate, not confirmed churn. Use the source observation end, not last customer transaction, as the administrative limit where coverage is established.

Assess whether the following can be defined consistently: initial paid subscription, active entitlement, grace period, confirmed first churn, reactivation, and corresponding payment events. Document ambiguous cases and compare candidate handling where economically material. An optional narrow grace-period sensitivity check is sufficient; do not run an exhaustive parameter search.

Estimate, for cohorts with adequate follow-up and under explicitly provisional lifecycle/payment rules:

- Number and fraction of customers with a confirmed first churn, and number and fraction reactivating within the economic horizon (report denominator: original eligible customers and/or confirmed churners).
- Distribution of delay between churn and reactivation, with the chosen time origin stated.
- Share of total recorded payments within the horizon attributable to events after the first churn; define whether counted from effective or confirmation date and handle boundary events explicitly. Where relevant, distinguish payments after effective churn from payments attributable to a later episode.
- Variation by acquisition cohort and major billing-plan categories, if needed to judge model assumptions.

Do not use immature cohorts as though all later reactivations were observable. If a measure cannot be computed with defensible semantics, report it as unresolved and explain the impact. No arbitrary materiality threshold is prescribed. The owner will assess whether omitted reactivation payments would materially compromise the intended comparison.

**Output:** provisional lifecycle rule set, edge-case findings, estimates of reactivation frequency/economic significance, and a recommendation on whether a first-churn/renewal-based structured payment model appears viable. No final implementation or multi-state modeling.

### M0.5 — Temporal evaluation feasibility

For each relevant monthly acquisition cohort and candidate population, produce counts of customers eligible at day 30 and day 60, customers with complete payment follow-up to day 90 and day 180, and customers with sufficient follow-up to ascertain relevant churn events (including the grace period). Explicitly state the horizon/date convention. Use reliable coverage, not the presence of later payments, to determine label maturity. Retain known churners in the monetary cohort denominator.

Produce a concrete calendar for the 180-day design including chronological training, validation and held-out test cohorts, fitting/tuning dates, prediction dates, and label availability/maturation dates. Show the same evaluation population can be used at both landmarks. Demonstrate the following constraints:

```
latest permitted feature availability <= prediction date
training label availability <= model fitting date
validation information used for selection <= final model selection/refit date
held-out test predictions occur after the relevant model selection/fitting date
complete test payment follow-up <= reliable observation end
```

For survival, note how right censoring and the delayed churn confirmation are handled. If using an expiration-based event date, ensure no retrospective knowledge leaks into features or risk-set eligibility. Full-horizon follow-up is necessary for ordinary fixed-horizon payment evaluation, but survival training can use appropriately censored observations as long as available data are truncated at fit time. Flag undated membership snapshots as unsafe for historical features unless availability can be established.

Quantify the number of distinct mature evaluation cohorts, not just customer counts. Assess feasibility of at least two chronological evaluation cutoffs while preserving an untouched final test. If this cannot be achieved, document the constraint and propose the smallest defensible adjustment. Compare against a 90-day horizon if the 180-day design is constrained; do not change the horizon without owner review.

M0 may use aggregate feasibility diagnostics from the source to establish coverage and define candidate rules; do not use final-test model performance or tune models in M0. Flag any future outcome-driven design choices for review before freezing the evaluation protocol.

**Output:** cohort-maturity table, dated split proposal(s), feasibility conclusion and recommended horizon/landmarks. Explicitly report any unresolved inability to produce a defensible train/validation/test calendar.

### M0.6 — Computational feasibility

Measure available disk and memory as relevant; source and converted file sizes; ingestion/conversion runtime; runtime and approximate peak memory for representative aggregates; whether full-data processing is practical. Clearly distinguish measurements from estimates and record the local environment.

If necessary, recommend customer-level deterministic sampling or a narrower data scope. Do not introduce distributed compute, cloud services or a new framework to solve speculative problems. If resource constraints prevent full execution, report partial results and the untested portions.

**Output:** resource report and recommended execution strategy for M1.

## 4. Decision gates

M0 recommendations must link to concrete diagnostics. Do not invent thresholds or force a positive result.

| Finding | Candidate action (owner approval required) |
|---|---|
| Adequate acquisition, monetary/lifecycle semantics, temporal coverage and access | Proceed with original design |
| Acquisition cannot be reliably identified | Consider new observed subscription episodes; revise business estimand |
| Insufficient temporal evaluation at 180 days | Evaluate fallback 90-day horizon |
| Reactivation revenue economically small | Consider first-churn simplification and quantify omitted payments |
| Reactivation economically important or plans irregular | Revise structured monetization or separate survival from direct CLV; avoid multi-state scope expansion by default |
| Resource pressure | Deterministic customer-level sampling with full histories |
| Irreducibly ambiguous payment semantics | Revise monetary target or reject dataset |
| Usage or publication incompatible with portfolio | Reject for public V1 and consider alternative dataset |
| Access or permission unresolved | Mark blocked/conditional, specify owner action; do not represent M0 as a passed gate |

A **go** requires a defensible path to the intended target and population, a dated chronological evaluation plan spanning multiple cohorts, manageable resources, and usage/publication compatibility. A **conditional go** is a recommendation for an explicitly bounded adjustment or resolution, not permission to proceed automatically. A **no-go** requires explaining the failed prerequisite and smallest sensible alternative. Separate empirical conclusions from recommendations.

## 5. Deliverables and reproducibility

Keep the implementation proportionate. Suggested output locations (create only those needed):

```text
docs/milestone_reports/m0_report.md
scripts/                         # minimal executable profiling entry point(s)
artifacts/m0/                    # audit tables/figures, local or shareable as permitted
```

The report should include:

1. Executive recommendation (`go`, `conditional go`, `no-go`, or `blocked`) and the decisions needed from the owner.
2. Source inventory, coverage and licensing/access evidence, with links and version identifiers.
3. Structural/monetary integrity findings and unresolved semantics.
4. Acquisition population comparisons and cohort maturity table.
5. Lifecycle feasibility, edge-case interpretations, reactivation estimates and limitations.
6. Concrete temporal evaluation proposal and alternative only where warranted.
7. Resource measurements and any sampling/coverage limitations.
8. Recommended changes to provisional project-design parameters, with evidence and tradeoffs.
9. Reproduction commands, environment/dependencies, artifact paths, and validation checks performed; clearly identify diagnostics not run.

Use aggregate machine-readable tables (CSV/JSON or equivalent) for key quantitative diagnostics where helpful and allowed. Do not publish restricted data or assume aggregate artifacts are automatically redistributable. Keep report references to local/private artifacts clearly marked.

Minimum validation: reconcile row and customer counts; check join multiplicity; verify coverage and maturity calculations; verify sampling determinism/full-history retention if sampling is used; check representative lifecycle histories and date-boundary cases; ensure no sensitive credentials or restricted data enter version control. Document any tests not performed. Use small synthetic fixtures for checking edge-case logic if helpful, never as substitutes for observed-data feasibility evidence.

## 6. Completion and handoff

M0 is complete when the audit provides enough evidence to make an owner-reviewed decision, or documents a concrete blocker preventing that decision. A completed report with a blocker is not a passed feasibility gate.

- No model training, dbt production implementation, or M1 execution during M0.
- No silent changes to the business question, population, target, horizon, or lifecycle definition.
- No commits or push.
- Report what remains uncertain and what requires manual access, further investigation, or owner approval.

After owner review, update the project design with approved decisions and define the M1 data contracts. The next milestone must not be started automatically.
