# Early Customer Value Prediction

How much of a subscriber’s remaining recorded eligible payments through acquisition day 180 can be predicted from information available at day 30 or day 60—and does explicitly modeling first-episode churn improve those forecasts? This chapter answers those questions on a later acquisition cohort, after models were selected on earlier data, refit on pooled development acquisitions, scored under an outcome-blind prediction freeze, and evaluated only then against mature monetary labels. Methods, populations, and architectures are defined in [Customer Value Modeling](../methodology/customer_value_modeling.md) and the [Temporal Evaluation Protocol](../methodology/evaluation_protocol.md). Descriptive payment and reactivation patterns that motivate a monetary population broader than the survival risk set appear in [Customer Retention, Renewal Timing and Reactivation](retention_analysis.md). Survival discrimination, calibration, and their limits for economic plug-in use are reported in [Predicting Subscription Churn with Discrete-Time Survival Models](survival_results.md).

## Opening summary

On **80,799** held-out mature customers, **direct histogram gradient boosting** (**D2**) reduces root mean squared error (RMSE) of remaining payments through **H180** by about **32** New Taiwan dollars (NTD) at the day-30 landmark and **54** NTD at day 60 relative to a frozen development **historical-mean baseline** (**B0**), corresponding to MSE skill of about **0.20** and **0.38** on the full monetary population **F**. A **two-part occurrence–amount model** (**D3**) improves slightly further at both landmarks. **Survival-conditioned monetary prediction** (**S2a-Full**, with **Hybrid-S2a** routing risk-set customers through survival weights and scoring the complement with D2) reaches the best full-population RMSE in this family (~**260** NTD at L30; ~**198** NTD at L60).

Nine **confirmatory** paired RMSE contrasts were prespecified with **10,000** customer-level bootstrap replicates and **Bonferroni** adjustment ($k=9$). **Eight** adjusted intervals exclude zero; they do **not** all agree with the direction observed on development validation—**three** primary contrasts **reversed** (survival-conditioned versus specialized direct regression on **R**, and two-part versus direct at L60), while **five** retained the earlier direction with multiplicity-adjusted support. One contrast (multi-interval **S2b** versus binary-scenario **S2a** on **R** at L60) is **inconclusive**.

Waiting from day 30 to day 60 on the **same** customers cuts D2 MSE by about **43%** and raises skill by about **0.18**, partly because the remaining-payment window shortens and partly because an extra month of history is observed. Absolute **H150** survival probabilities from the Full discrete-time model **overstate churn** on held-out data (signed terminal survival gaps about **−10.16** and **−7.00** percentage points at L30 and L60), so survival outputs are useful for **ranking** and for **weighting** monetary scenarios, not as actuarial rates without recalibration.

**Retrospective** diagnostics show that customers with **later plan or price changes** (identified only after the payment window) are a small share of **F** but account for a large share of squared error. **Post hoc** segment decompositions show that **where** two-part and hybrid gains arise differs sharply between landmarks. Recorded eligible payments are not revenue or profit; bootstrap intervals quantify sampling variability within this cohort, not uncertainty across future calendars or refits.

---

## 6.1 Evaluation population and targets

### Held-out design

Final evaluation uses acquisitions with dates **2016-07-01** through **2016-09-30**, observed through **2017-03-31**. Hyperparameters and protocol details were fixed on initial training and validation partitions; a pooled refit on development data preceded **outcome-blind** scoring of held-out customers. Development scores informed model and ridge-penalty selection but do not substitute for the held-out contrasts below. The [evaluation protocol](../methodology/evaluation_protocol.md) states partition rules, maturity, and bootstrap policy.

### Populations at each landmark

Monetary models share nested populations ([customer value modeling](../methodology/customer_value_modeling.md)):

| Symbol | Meaning | L30 count | L60 count |
|---|---|---:|---:|
| **F** | Full mature monetary population (churned and reactivated customers retained) | 80,799 | 80,799 |
| **R** | **F** ∩ inclusive-active first-episode survival risk set at $T=A+L$ | 79,506 | 71,523 |
| **S** | **R** ∩ structured monthly-plan comparator (unambiguous 30-day plan at $T$) | 69,565 | 62,081 |

$L30$ and $L60$ risk-set sizes differ because entitlement state and episode resolution evolve between landmarks. Comparisons on **R** or **S** are **conditional** estimands; they must not be read as marginal performance over all payers without explicit hybrid routing on **F**.

### Target and horizons

Let $P(T)$ denote cumulative recorded eligible payments from acquisition through landmark date $T=A+L$. The primary label is **remaining payments** through acquisition day **180**:

$$
Y_{L} = P(A+180) - P(T).
$$

**H150** supports survival and structured renewal machinery; **H180** is the monetary evaluation horizon. Survival curves are not extrapolated beyond validated H150 residual grids when forming survival-conditioned payment forecasts ([customer value modeling](../methodology/customer_value_modeling.md), §6).

On **F**, mean remaining $Y_L$ is **455.60** NTD at L30 and **366.35** NTD at L60 on the same 80,799 customers—the target shrinks mechanically when the landmark moves forward because fewer days remain in the $A+180$ window. Many customers have $Y_L=0$ despite nonzero $P(T)$; models are scored with a nonnegative projection of continuous regressors before RMSE ([evaluation protocol](../methodology/evaluation_protocol.md)).

### Baselines

**B0** is the frozen development mean of $Y_L$ on **F** by landmark, not the held-out mean. MSE skill is

$$
1 - \frac{\mathrm{MSE}_{\mathrm{model}}}{\mathrm{MSE}_{\mathrm{B0}}},
$$

so B0 skill is zero by construction on each landmark.

---

## 6.2 Early customer value prediction

### Full-population H180 performance

Table 1 reports **confirmatory** held-out RMSE and MSE skill on **F** for the main architectures. Short IDs follow introduced names; see [customer value modeling](../methodology/customer_value_modeling.md) for definitions.

| Model | L30 RMSE | L30 skill | L60 RMSE | L60 skill |
|---|---:|---:|---:|---:|
| Historical mean (B0) | 297.55 | 0.0000 | 254.69 | 0.0000 |
| Ridge remaining-payments regression (D1) | 279.36 | 0.1185 | 199.76 | 0.3848 |
| Histogram gradient boosting (D2) | 265.72 | 0.2025 | 200.31 | 0.3814 |
| Two-part occurrence × amount (D3) | 262.89 | 0.2194 | 197.78 | 0.3970 |
| Hybrid survival-conditioned S2a (Hybrid-S2a) | 260.37 | 0.2343 | 197.87 | 0.3964 |
| Hybrid survival-conditioned S2b (Hybrid-S2b) | 259.74 | 0.2380 | 197.92 | 0.3961 |

**Interpretation.** Early point-in-time features carry substantial signal: D2 explains about **20%** of held-out MSE relative to B0 at L30 and about **38%** at L60—an absolute RMSE reduction of roughly **12%** and **21%** versus B0. D1, a linear ridge model, captures most of the L60 gain but lags D2 at L30, consistent with nonlinear interactions in payment timing and customer history. D3 and the hybrids squeeze further error, with hybrids best on **F** primarily by improving predictions on **R** while leaving the **F ∖ R** route on D2 ([routing identity](../methodology/customer_value_modeling.md), §7).

Skill and RMSE are not interchangeable across landmarks: L60 targets have lower variance and means than L30 on identical customers, so raw RMSE levels drop even when predictability from features changes.

### Practical magnitude

Typical remaining-payment means are **456** NTD (L30) and **366** NTD (L60). A **~32** NTD RMSE gap (D2 versus B0 at L30) is modest relative to the mean—individual forecasts remain noisy—but it is large compared with the **~2.8** NTD incremental RMSE gain from D3 over D2 at L30, which is nevertheless **confirmatory** under multiplicity control (Section 6.3). Product-facing uses should align metrics with the decision: individual loss minimization favors direct and two-part models; cohort planning must examine aggregate signed error separately (Section 6.9).

---

## 6.3 Primary statistical evidence

### Estimand and inference

Prespecified **primary** evidence compares paired RMSE differences on common customers:

$$
\Delta\mathrm{RMSE} = \mathrm{RMSE}(\text{model A}) - \mathrm{RMSE}(\text{model B}),
$$

with **negative** values favoring **A**. **10,000** customer-level bootstrap replicates yield nominal 95% percentile intervals; **Bonferroni** intervals adjust for nine primary tests ($k=9$). These are **confirmatory** held-out contrasts; they supersede development validation ordering for final claims.

### Primary contrast table

| ID | Contrast (A − B) | Pop. | Landmark | $\Delta$RMSE (NTD) | Nominal 95% CI | Bonferroni 95% CI | Adj. excludes 0? |
|---|---|---|---:|---:|---|---|:---:|
| P1 | D2 − B0 | F | L30 | −31.83 | [−32.64, −31.03] | [−32.98, −30.65] | yes |
| P2 | D3 − D2 | F | L30 | −2.83 | [−3.09, −2.57] | [−3.19, −2.47] | yes |
| P3 | S2a-Full − D2-R | R | L30 | −6.80 | [−7.32, −6.27] | [−7.52, −6.06] | yes |
| P4 | S2b-Full − S2a-Full | R | L30 | −0.65 | [−0.80, −0.49] | [−0.87, −0.43] | yes |
| P5 | D2 − B0 | F | L60 | −54.38 | [−55.77, −53.00] | [−56.33, −52.42] | yes |
| P6 | D3 − D2 | F | L60 | −2.53 | [−2.83, −2.23] | [−2.98, −2.11] | yes |
| P7 | S2a-Full − D2-R | R | L60 | −4.98 | [−5.59, −4.36] | [−5.85, −4.11] | yes |
| P8 | S2b-Full − S2a-Full | R | L60 | +0.06 | [−0.04, 0.16] | [−0.08, 0.20] | **no** |
| P9 | D2@L60 − D2@L30 | F | paired | −65.41 | [−67.48, −63.41] | [−68.32, −62.58] | yes |

### Classification versus development validation

Eight Bonferroni intervals **exclude zero**, but statistical significance does not imply agreement with development validation:

| Category | Primary IDs | Interpretation |
|---|---|---|
| **Direction retained** with adjusted evidence | P1, P2, P4, P5, P9 | Held-out favors the same model ordering as development for these contrasts (e.g., D2 over B0; D3 over D2 at L30; S2b over S2a at L30; large L60 D2 gain; waiting benefit). |
| **Direction reversed** with adjusted evidence | P3, P6, P7 | Held-out favors survival-conditioned **S2a-Full** over specialized direct **D2-R** on **R** (P3, P7)—development favored **D2-R**—and L60 **D3** over **D2** (P6) reverses the small development edge for D2 at L60. |
| **Inconclusive** | P8 | Multi-interval **S2b** does not reliably beat **S2a** on **R** at L60 at the Bonferroni level. |

Do **not** interpret the eight significant contrasts as eight **replications** of validation direction; **three** explicitly **reverse** it with adjusted intervals.

Companion statistics for **P9** on identical **F** customers: relative **MSE reduction** for D2 from L30 to L60 is **0.4317** (nominal 95% CI **[0.420, 0.444]**); **MSE skill change** is **0.1789** (nominal 95% CI **[0.171, 0.187]**). Both support waiting, separate from P9’s RMSE contrast.

---

## 6.4 Value of waiting

### Paired landmark comparison

All **80,799** held-out customers appear at both landmarks. Moving from L30 to L60:

- Mean remaining payments fall from **455.60** to **366.35** NTD.
- D2 RMSE falls from **265.72** to **200.31** NTD (**P9**, $\Delta\mathrm{RMSE} = -65.41$ NTD, Bonferroni-supported).
- D2 MSE skill rises from **0.2025** to **0.3814**.

The **confirmatory** relative MSE reduction (**0.4317**) partitions improvement into (i) a **shorter, lower-variance target**—remaining payment mass has fewer days to accumulate—and (ii) **additional observed history** between day 30 and day 60. B0’s held-out MSE also shrinks between landmarks because the label variance contracts; D2’s skill still increases sharply, so the waiting effect is not purely mechanical horizon truncation.

### How to report waiting honestly

Marketing analytics sometimes treat “predict at day 60” as universally better because RMSE drops. Here, RMSE is computed on **remaining** payments, not lifetime totals through day 180. Earlier scores answer an earlier operational question (“how much will they still pay **after today** through day 180?”). Waiting trades timeliness for accuracy on that conditional remainder.

---

## 6.5 Two-part modeling

### Confirmatory contrasts

**D3** separates $\mathbb{P}(Y_L>0\mid X_T)$ from $\mathbb{E}[Y_L\mid Y_L>0, X_T]$ and multiplies the parts ([customer value modeling](../methodology/customer_value_modeling.md), §4). On held-out **F**:

- **L30:** **P2** favors D3 over D2 ($\Delta\mathrm{RMSE}=-2.83$ NTD; Bonferroni-supported)—aligned with development.
- **L60:** **P6** also favors D3 ($\Delta\mathrm{RMSE}=-2.53$ NTD; Bonferroni-supported) but **reverses** development, where direct D2 held a slight edge.

Magnitudes are small relative to D2 versus B0, yet they are precise: explicit zero mass helps when many customers contribute no further payments despite active entitlement.

### Occurrence versus amount (diagnostic framing)

Development diagnostics (not additional confirmatory tests) examine whether gains concentrate in classification of future payers or in amounts among payers. On held-out data the two landmarks disagree about **which subpopulation** drives D3’s extra skill (Section 6.11). Treat occurrence–amount balance as **empirical**, not as proof that two-part models dominate direct regression in every segment.

---

## 6.6 Survival-conditioned prediction

### Comparator choice matters

**D2-R** retrains gradient boosting on **R** only—the natural **direct** comparator when survival probabilities are defined. **D2** trained on **F**, restricted to **R** at scoring time, answers a different question (full-population feature learning versus risk-set specialization). **S2a-Full** fits scenario-specific regressors and marginalizes with **Full** discrete-time survival weights ([customer value modeling](../methodology/customer_value_modeling.md), §6).

**Confirmatory** held-out results on **R**:

| Contrast | L30 $\Delta$RMSE (NTD) | L60 $\Delta$RMSE (NTD) | Versus development |
|---|---:|---:|---|
| S2a-Full − D2-R | −6.80 | −4.98 | **Reversal** (development favored D2-R) |

**S2b** versus **S2a** on **R**:

| Landmark | $\Delta$RMSE (NTD) | Bonferroni |
|---|---:|---|
| L30 | −0.65 | excludes 0 (P4) |
| L60 | +0.06 | **inconclusive** (P8) |

Finer churn-time intervals (**S2b**) add a small, confirmatory improvement at L30 only; at L60 the incremental gain is indistinguishable from zero after adjustment.

### Hybrids on the full population

**Hybrid-S2a** and **Hybrid-S2b** apply S2 on **R** and D2 on **F ∖ R**, yielding the best **F** RMSE in Table 1. Squared-error gains on **F** decompose into a risk-set contrast weighted by $n_R/n_F$ ([routing identity](../methodology/customer_value_modeling.md)); RMSE differences across populations do not obey the same identity.

### Development-to-held-out ordering

Survival-conditioned models **underperformed** D2-R on development validation but **outperform** on held-out with Bonferroni support (P3, P7). Plausible explanations **coexist** and are not identifiable from a single held-out window: refit sample composition, calendar shift in churn and payment regimes, and coupling between survival weights and monetary scenario surfaces. Describe this as **temporal stability** of comparative performance, not as evidence that development evaluation was incorrectly executed. Full survival remains the **prespecified primary** weight source; **Temporal** and Kaplan–Meier sensitivities are secondary stress tests (Section 6.8).

---

## 6.7 Structured renewal

**Structured H150 renewal models (S1)** multiply a frozen price proxy by survival-weighted renewal opportunities on population **S**, targeting payments through **day 150** only ([customer value modeling](../methodology/customer_value_modeling.md), §5). They explain **mechanism**—billing cadence coupled to survival—rather than serving as the primary **H180** leaderboard model.

Held-out H150 contrasts on **S** (nominal intervals; not part of the nine primaries) show that Full-weighted S1 can beat H150-specific direct boosting (**D2-150**) at L60 while L30 comparisons are noisier. Absolute **H150** survival miscalibration (Section 6.9 and [survival results](survival_results.md)) limits interpreting S1 as a calibrated probability product for expected payments.

Keep **H150 structured renewal** conclusions separate from **H180** remaining-payment rankings in Table 1: schedules and survival grids do not extend the estimand to day 180 without the learned monetary tails embedded in D2, D3, and S2.

---

## 6.8 Survival-to-monetary error propagation

Survival-conditioned forecasts combine **weights** $\widehat\pi$ from predicted survival with **conditional payment surfaces** $\widehat m$ given discrete churn scenarios. Fixed scenario regressors, a decomposition into probability-induced error, monetary error given realized scenarios, and a **cross term** appears in [customer value modeling](../methodology/customer_value_modeling.md), §8:

$$
\mathrm{MSE} = \mathbb{E}[e_{\mathrm{prob}}^2] + \mathbb{E}[e_{\mathrm{mon}}^2] + 2\,\mathbb{E}[e_{\mathrm{prob}}\, e_{\mathrm{mon}}].
$$

**Why better survival need not help money.** Survival models optimize proper scores on **survival indicators**, not on $Y_L$. A survival specification can improve Mean Daily Brier while shifting $\widehat\pi$ in regions where $|m_1(X)-m_0(X)|$ is large, inflating $e_{\mathrm{prob}}$. Conversely, a negative cross term can make monetary MSE **improve** when survival scores worsen—an empirical finite-sample pattern, not population orthogonality.

**Validation versus held-out.** Development validation often showed Full-weighted S2 **losing** to Temporal-weighted variants on monetary MSE despite better survival scores—large positive cross terms. Held-out L30 monetary ordering between Full and Temporal **also reverses** relative to development for some contrasts; L60 patterns differ. **Exploratory** Kaplan–Meier-weighted sensitivities illustrate the same mechanism: coarse survival inputs can accidentally help monetary RMSE on a fixed S2 regressor when probability errors cancel monetary errors.

Do **not** treat any single survival source as universally best for monetary prediction; treat decompositions as **diagnostic**, not confirmatory evidence.

---

## 6.9 Ranking and aggregate prediction

### Survival ranking on held-out **R**

For **first-episode churn through H150**, Full discrete-time survival **discriminates** strongly: at L60, about **62.8%** of events fall among the **highest-risk 20%** of customers ranked by terminal cumulative churn risk (versus 20% under random targeting). This is **confirmatory descriptive** performance on held-out data ([survival results](survival_results.md)).

### Calibration limits

Signed **H150 survival gap** (mean predicted survival minus mean observed survival) for Full is about **−10.16** percentage points at L30 and **−7.00** percentage points at L60—negative gaps indicate **underpredicted survival** / **overpredicted churn**. **Post hoc** band analysis reports customers with remaining entitlement **1–7** days at the landmark as about **30.2%** of **R** at L30 and **54.9%** at L60, contributing about **70%** of the aggregate signed gap at **both** landmarks. Band shares and gap contributions are **exploratory**; they explain **where** calibration fails, not a prespecified hypothesis test.

Plugging $\widehat S$ into formulas without adjustment will bias survival-conditioned **payment** forecasts whenever $|m_1-m_0|$ is large, even when rankings are useful for outreach prioritization.

### Monetary ranking and cohort bias

Customer-level RMSE improvements in Table 1 do not imply unbiased **cohort totals**. Direct and two-part models can exhibit systematic **underprediction** on held-out months when a few customers with large realized $Y_L$ align with retrospective commercial-transition groups (Section 6.10). **Value capture** metrics for monetary ranking (fraction of total remaining payments captured in the top predictive deciles) are secondary to the prespecified RMSE contrasts; they are reported in evaluation aggregates but are not Bonferroni-primary. Good **individual** accuracy can coexist with **aggregate** shortfall when error heavy tails are concentrated in retrospectively identifiable minorities.

---

## 6.10 Commercial transitions and error concentration

### Retrospective transition groups

Some customers change **plan** or **observed price** **after** landmark date $T$ but before $A+180$. These events are **not** known at prediction time; they are identified **retrospectively** for diagnostic slicing only (**retrospective** analysis, not confirmatory tests).

Share of **F** with any subsequent plan or price change and share of **D2** squared error attributable to that group:

| Landmark | Share of **F** | Share of D2 SSE |
|---|---:|---:|
| L30 | 9.8% | 40.0% |
| L60 | 7.9% | 52.5% |

A **small minority** of customers contributes **disproportionate** squared error under direct boosting, intensifying at L60 when more payment path is revealed but transitions remain hard to anticipate from prefix features alone.

### Aggregate signed bias (**post hoc**)

**Post hoc** decomposition of **D2** mean signed error on held-out **F** attributes roughly **65%** (L30) and **72%** (L60) of aggregate underprediction bias to transition-related groups—patterns derived from development-era diagnostics extended descriptively to held-out labels. This supports interpreting cohort-level shortfall as concentrated in commercially unstable paths, **not** as proof that transitions are unpredictable in principle or caused by a single mechanism.

These groups cannot be used as prediction-time inputs without leakage. They inform product and modeling risk: forecasts at $T$ are conditional on **observable** state, not on future commercial decisions.

---

## 6.11 Segment heterogeneity

### **Post hoc** squared-error shares

Subpopulations **S** (structured monthly) and **R ∖ S** (risk-set customers without unambiguous 30-day plan at $T$) nest within **F**. **Post hoc** held-out decompositions attribute **total SSE improvement** of selected contrasts to each segment. These are **exploratory**—not prespecified primary tests—and describe **where** gains accumulated, not **why** at the customer level.

| Contrast (held-out) | Landmark | Dominant segment for SSE improvement |
|---|---|---|
| D3 − D2 | L30 | **S** (~80% of improvement) |
| D3 − D2 | L60 | **R ∖ S** (~92% of improvement) |
| Hybrid-S2a − D2 | L60 | **R ∖ S** (~90% of improvement) |

At L60, **R ∖ S** is about **11.7%** of **F** but absorbs most D3 and Hybrid-S2a squared-error gains over D2—customers with messier plan observability at $T$ benefit more from explicit zero modeling and survival weighting. At L30, two-part gains concentrate in the larger **S** subset (~80%), reversing the L60 pattern (**P6 reversal** aligns with this shift).

**Coincidence, not identity.** D3 and Hybrid-S2a both improve most in broadly similar **segments** at L60, but occurrence–amount factorization and survival marginalization are different mechanisms; shared segment totals do not imply the same customers or the same error components drive both.

### Composition of **R ∖ S**

Customers outside **S** often have ambiguous or non-30-day plan snapshots at $T$ while still in the survival risk set. Descriptive retention evidence shows plan-mix shifts across development partitions ([retention analysis](retention_analysis.md)); held-out acquisition months differ similarly. Segment stories therefore intertwine **model architecture** and **observable billing heterogeneity**.

---

## 6.12 Limitations and conclusions

### Answers to the motivating questions

1. **Can early features beat a historical mean for remaining H180 payments?** **Yes (confirmatory).** D2 sharply beats B0 on held-out **F** (P1, P5); ridge models capture much of L60 signal.
2. **Does waiting until day 60 help on the same customers?** **Yes (confirmatory).** P9 and companion MSE reductions show large gains, with both horizon truncation and extra history contributing.
3. **Does an explicit two-part zero–amount split help?** **Yes (confirmatory)** at both landmarks (P2, P6), with **segment locus reversing** between L30 and L60 (**post hoc**).
4. **Does survival-conditioned prediction beat specialized direct regression on the risk set?** **On held-out, yes (confirmatory)** (P3, P7), **reversing** development ordering; comparators and weight sources must be stated explicitly.
5. **Does finer churn-time discretization (S2b) beat S2a?** **Small L30 gain (confirmatory, P4); L60 inconclusive (P8).**
6. **Can churn models support value prediction?** **Partially.** Ranking and S2 weighting help monetary RMSE, but **H150** probabilities are miscalibrated in the large ([survival results](survival_results.md)); structured H150 renewal is mechanistic, not a substitute for H180 leaders.

### Stable versus uncertain conclusions

| Stable on held-out (multiplicity-adjusted where primary) | Changed or uncertain |
|---|---|
| Direct learning dominates historical means; waiting helps D2 | Exact D1 versus D2 ordering at L60 among linear versus boosted direct paths (secondary) |
| D3 improves RMSE over D2 at both landmarks | Whether D3’s edge **replicates** development at L60 **directionally** (reversed, yet still significant) |
| Hybrids best **F** RMSE in Table 1 | Magnitude of hybrid edge over D3 on **F** (not primary) |
| S2a beats D2-R on **R** | Whether S2 **replicates** development (reversed) |
| Eight of nine primaries reject null $\Delta$RMSE$=0$ | Whether S2b beats S2a at L60 (inconclusive) |

### Scope and ethics of use

- **Payments ≠ profit**; remaining payments through day 180 are not lifetime value.
- **First-episode survival ≠ total economic relationship**; reactivation and post-churn payments remain in **F** ([retention analysis](retention_analysis.md)).
- **One held-out acquisition window**; customer bootstrap intervals do not span refit or future macro conditions.
- **No causal claims** about interventions, campaigns, or plan changes.
- **Retrospective** transition labels and **post hoc** segments must not leak into features.

### Navigation

| Topic | Document |
|---|---|
| Monetary estimands, models, error algebra | [Customer Value Modeling](../methodology/customer_value_modeling.md) |
| Partitions, freeze, bootstrap, nine primaries | [Temporal Evaluation Protocol](../methodology/evaluation_protocol.md) |
| Held-out survival metrics and calibration | [Survival Results](survival_results.md) |
| Descriptive retention and reactivation | [Retention Analysis](retention_analysis.md) |

Reproduction of aggregate scores requires the pipeline described in [Reproducing the Analysis](../reproducibility.md). Figures for primary contrasts and segment decompositions will be added in a later curation pass; numeric claims in this chapter are authoritative for held-out evaluation.

---

**Summary.** Held-out evaluation on 80,799 customers shows that nonlinear direct regression, two-part modeling, and hybrid survival-conditioned predictors substantially reduce remaining-payment error through day 180, with the largest confirmatory gains from beating historical means and from waiting to day 60. Multiplicity-adjusted inference supports most prespecified contrasts but reveals important **reversals** relative to development validation for survival-conditioned versus direct risk-set models and for two-part gains at L60. Retrospective commercial transitions and **post hoc** segments localize failure modes; survival outputs rank churn well but remain miscalibrated for naive probability plug-in. Choose models and landmarks to match whether the decision needs individual accuracy, ranking, cohort totals, or calibrated survival—and state limitations accordingly.