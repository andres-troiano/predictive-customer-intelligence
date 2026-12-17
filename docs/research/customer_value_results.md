# Early Customer Value Prediction

How much of a subscriber’s remaining recorded eligible payments through acquisition day 180 can be predicted from information available at day 30 or day 60—and does explicitly modeling first-episode churn improve those forecasts?

Methods: [Customer Value Modeling](../methodology/customer_value_modeling.md), [Evaluation Protocol](../methodology/evaluation_protocol.md). Context: [Retention Analysis](retention_analysis.md), [Survival Results](survival_results.md).

**Held-out snapshot.** On 80,799 mature customers acquired 2016-07-01–2016-09-30, direct gradient boosting (D2) cuts root mean squared error (RMSE) of remaining payments by about 31.83 NTD (10.7%) at day 30 and 54.38 NTD (21.4%) at day 60 versus a frozen historical-mean baseline (B0). Mean squared error (MSE) skill—relative MSE reduction versus that frozen baseline—is 0.203 and 0.381. Among listed full-population forecasts, the lowest observed RMSE is Hybrid-S2b at day 30 (259.74 NTD) and the two-part model (D3) at day 60 (197.78 NTD). These are descriptive rankings, not primary tests of D3 versus hybrids.

![How much each model reduces MSE versus the frozen historical mean (held-out F).](../figures/heldout_mse_skill_F.png)

*Descriptive MSE skill on remaining payments through day 180. At day 60 the listed architectures cluster tightly (about 38–40% skill), with Ridge competitive on RMSE; this is not a claim of statistical equivalence.*

## Evaluation population and targets

Populations nest as S ⊆ R ⊆ F: structured monthly-plan customers (S) within the survival risk set (R) within the full mature monetary population (F). H150 supports survival and structured renewal; H180 is the monetary horizon. Survival-conditioned models use day-150 scenario probabilities without extrapolating survival beyond that grid.

| Item | Day 30 | Day 60 |
|---|---:|---:|
| $n_{\mathrm{F}}$ | 80,799 | 80,799 |
| $n_{\mathrm{R}}$ | 79,506 | 71,523 |
| $n_{\mathrm{S}}$ | 69,565 | 62,081 |
| Mean remaining $Y_L$ (NTD) | 455.60 | 366.35 |
| Zero-payment prevalence | 16.3% | 19.9% |
| Frozen B0 mean (NTD) | 410.37 | 327.08 |

## Early customer value prediction on F

Scored (nonnegative) remaining-payment metrics through day 180. RMSE/MAE in NTD; skill is MSE reduction versus the frozen historical mean. Mean signed error and aggregate relative error summarize directional bias.

**Day 30**

| Model | RMSE | MAE | Skill | Mean signed | Agg. rel. |
|---|---:|---:|---:|---:|---:|
| Historical mean (B0) | 297.55 | 214.83 | 0.000 | −45.23 | −9.9% |
| Ridge (D1) | 279.36 | 196.56 | 0.119 | −32.19 | −7.1% |
| Direct boosting (D2) | 265.72 | 164.62 | 0.203 | −46.09 | −10.1% |
| Two-part (D3) | 262.89 | 162.00 | 0.219 | −44.29 | −9.7% |
| Hybrid-S2a | 260.37 | 163.26 | 0.234 | −41.25 | −9.1% |
| Hybrid-S2b | 259.74 | 162.94 | 0.238 | −43.10 | −9.5% |

**Day 60**

| Model | RMSE | MAE | Skill | Mean signed | Agg. rel. |
|---|---:|---:|---:|---:|---:|
| Historical mean (B0) | 254.69 | 190.49 | 0.000 | −39.28 | −10.7% |
| Ridge (D1) | 199.76 | 108.80 | 0.385 | −23.12 | −6.3% |
| Direct boosting (D2) | 200.31 | 107.67 | 0.381 | −34.28 | −9.4% |
| Two-part (D3) | 197.78 | 105.98 | 0.397 | −31.38 | −8.6% |
| Hybrid-S2a | 197.87 | 108.13 | 0.396 | −36.88 | −10.1% |
| Hybrid-S2b | 197.92 | 107.99 | 0.396 | −36.93 | −10.1% |

Among listed forecasts, Hybrid-S2b has the lowest day-30 RMSE and D3 the lowest day-60 RMSE; D3 has the lowest listed MAE at both landmarks. These are descriptive rankings. Supported primary comparisons are the nine Bonferroni-adjusted ΔRMSE contrasts below—not a universal superiority claim. At day 60, Ridge has slightly lower observed RMSE than D2; that secondary difference is inconclusive. Absolute D2−B0 RMSE reductions are 31.83 and 54.38 NTD (about 10.7% and 21.4% relative to B0 RMSE).

Individual accuracy and aggregate forecasting need not agree. At day 60 on F, D3 has the lowest observed RMSE and MAE among the listed forecasts, while Ridge has the smallest absolute aggregate relative error (about **6.3%**, versus **8.6%** for D3). This is a descriptive observation, not a claim of general superiority.

## Primary statistical evidence

Estimand: $\Delta\mathrm{RMSE}=\mathrm{RMSE}_A-\mathrm{RMSE}_B$ on remaining H180 payments (scored); **negative favors $A$**. Ten thousand customer bootstraps; Bonferroni-adjusted intervals target 95% **family** coverage for nine prespecified contrasts ($k=9$; per-contrast quantile level about 99.44%). Only these nine ΔRMSE contrasts receive that adjustment.

| ID | Contrast | Pop. | Day | ΔRMSE | Nominal 95% CI | Bonferroni-adjusted CI | Excl. 0? |
|---|---|---|---|---:|---|---|:---:|
| P1 | D2 − B0 | F | 30 | −31.83 | [−32.64, −31.03] | [−32.98, −30.65] | yes |
| P2 | D3 − D2 | F | 30 | −2.83 | [−3.09, −2.57] | [−3.19, −2.47] | yes |
| P3 | S2a-Full − D2-R | R | 30 | −6.80 | [−7.32, −6.27] | [−7.52, −6.06] | yes |
| P4 | S2b-Full − S2a-Full | R | 30 | −0.65 | [−0.80, −0.49] | [−0.87, −0.43] | yes |
| P5 | D2 − B0 | F | 60 | −54.38 | [−55.77, −53.00] | [−56.33, −52.42] | yes |
| P6 | D3 − D2 | F | 60 | −2.53 | [−2.83, −2.23] | [−2.98, −2.11] | yes |
| P7 | S2a-Full − D2-R | R | 60 | −4.98 | [−5.59, −4.36] | [−5.85, −4.11] | yes |
| P8 | S2b-Full − S2a-Full | R | 60 | +0.06 | [−0.04, 0.16] | [−0.08, 0.20] | no |
| P9 | D2@60 − D2@30 | F | paired | −65.41 | [−67.48, −63.41] | [−68.32, −62.58] | yes |

![Nine primary ΔRMSE contrasts with Bonferroni-adjusted intervals (two panels; different horizontal scales).](../figures/primary_delta_rmse_forest.png)

*Negative favors the first model in each contrast. Panels use different horizontal scales; both show a zero reference. P8’s adjusted interval includes zero.*

Five contrasts (P1, P2, P4, P5, P9) agree in direction with development validation and exclude zero after adjustment; three (P3, P6, P7) reverse direction relative to validation and exclude zero; P8 includes zero. A reversal compares different fits and cohorts; it is not a formal test of a change in effect.

## Value of waiting

On the same 80,799 customers, D2 RMSE falls from 265.72 to 200.31 NTD (P9). Companion estimates with **nominal** intervals: relative MSE reduction 43.17% [41.96%, 44.41%]; skill change +17.89 percentage points [17.05, 18.73]. B0’s own MSE falls 26.7% between landmarks because the remaining target shrinks. Landmark, observed history, and fitted models change together—the comparison does not isolate causal shares of improvement or the economic value of waiting.

Adding observed payments through the landmark back to form total day-180 forecasts leaves the **error** for totals identical to the error for remaining payments at each landmark, because those early payments are known.

## Two-part modeling

P2 and P6 favor D3 over D2 with Bonferroni support. P6 reverses a small validation edge for D2. Occurrence and amount signed-error components (held-out F): at day 60, mean signed error −31.38 splits into occurrence about −7.05 and amount about −24.33 NTD. These components explain aggregate underprediction; they do **not** by themselves attribute the D3−D2 RMSE gain to either part.

## Survival-conditioned prediction

Primary comparator on R is **D2-R** (risk-set-trained boosting). Validation ΔRMSE for S2a-Full − D2-R was **+3.98** (day 30) and **+1.94** (day 60)—favoring D2-R. Held-out points are **−6.80** and **−4.98** (P3, P7).

**D2-on-R** (F-trained D2 restricted to R) is a different secondary comparator. Hybrid−D2 on F equals S2−D2-on-R on R in ΔSSE ([methodology](../methodology/customer_value_modeling.md)).

S2b versus S2a: small day-30 gain (P4); day 60 inconclusive (P8).

Structured renewal on S through day 150 (S1-Full versus D2-150; nominal intervals) is a separate H150 analysis: day-30 ΔRMSE ≈ +0.63 [−0.20, 1.46]; day 60 ≈ −6.15 [−6.84, −5.48]. It should not be read as an H180 full-population ranking.

## Survival-to-monetary error propagation

A survival-conditioned payment forecast can be wrong because the model assigns inaccurate probabilities to survival scenarios or because it estimates payments within those scenarios inaccurately. These errors can reinforce or partially offset each other. The cross term measures this interaction. The empirical decomposition uses fitted scenario amounts and realized scenario indicators as defined in the [methodology](../methodology/customer_value_modeling.md).

Diagnostic Full−Temporal decomposition for S2a (ΔMSE in NTD²; negative favors Full weights):

| Period | Day | Prob. component | Cross-term difference | Total ΔMSE |
|---|---|---:|---:|---:|
| Validation | 30 | −1635 | +5379 | +3744 |
| Held-out | 30 | −3079 | −3858 | −6936 |
| Validation | 60 | −1719 | +3730 | +2011 |
| Held-out | 60 | −532 | +451 | −82 |

Displayed components are independently rounded; their sum can differ slightly from the displayed total.

![S2a Full−Temporal monetary MSE decomposition (validation and held-out).](../figures/s2a_full_minus_temporal_decomp.png)

*Diagnostic. Negative ΔMSE favors Full.*

The probability component favors Full in all four settings. During validation, the cross-term difference more than offsets that advantage at both landmarks. On held-out day 30, both components favor Full. On held-out day 60, the components almost cancel—this near-zero total does not establish equivalence or superiority. Survival miscalibration does **not** guarantee signed payment bias whenever amount contrasts are large; signs, weights, and conditional monetary errors jointly determine the outcome.

## Ranking and aggregate prediction

Value capture at 20% of F (fraction of total remaining payments): at day 60, D3 captures 30.3% versus 20% random and 37.9% retrospective perfect ranking. Good individual RMSE can coexist with systematic underprediction: D3 underpredicts aggregate remaining payments by 8.6% at day 60.

Monthly signed aggregate relative errors for D2 on held-out F at day 60 (remaining-payment totals by acquisition month): about **−6.1%** (2016-07), **−8.6%** (2016-08), and **−14.8%** (2016-09).

## Commercial transitions and error concentration

![Customers who subsequently changed plan or price: share of customers, squared error, and net underprediction.](../figures/commercial_transition_shares.png)

*Held-out direct boosting; remaining payments through day 180. Net underprediction share is the group’s contribution to total signed underprediction, not its relative prediction error.*

At day 60, **7.9%** of customers subsequently changed plan or price within $(T,A+180]$. They accounted for **52.5%** of D2 squared error and about **72%** of D2’s net underprediction (signed contribution). At day 30 the corresponding shares are about 9.8%, 40.0%, and 64.9%. Membership uses future events and cannot be a prediction-time feature. Bias shares are post-hoc descriptive.

## Segment heterogeneity

$R\setminus S$ is an observable heterogeneous group—often longer-duration plans—not merely “poor observability.”

![Exploratory signed segment contributions to SSE reduction versus direct boosting.](../figures/segment_sse_contributions.png)

*Post-hoc. Populations nest as $S\subseteq R\subseteq F$; plotted bars are the mutually exclusive parts $F\setminus R$, $R\setminus S$, and $S$. Positive favors the first-named model.*

At day 30, S is 86.1% of F and accounts for 79.7% of the D3−D2 SSE improvement—a large total share that need not be disproportionate per customer. At day 60, $R\setminus S$ is 11.7% of F but accounts for 92.1% of D3−D2 and 89.8% of Hybrid-S2a−D2 SSE improvements. This landmark pattern is distinct from the P6 validation-to-held-out reversal.

## Limitations and conclusions

Early features beat a frozen historical mean for remaining H180 payments (P1, P5). Waiting to day 60 lowers D2 RMSE and MSE on the same customers (P9), with a shorter target and more history; causal shares are not identified. Two-part and survival-conditioned models improve further on some metrics; preferred architecture depends on RMSE, MAE, ranking, or aggregate bias. Survival-conditioned models beat D2-R on held-out R after reversing validation ordering (P3, P7). Absolute H150 probabilities overstate churn; ranking remains useful ([survival results](survival_results.md)).

Stable under multiplicity-adjusted held-out tests: large D2−B0 gains; waiting effect; day-30 D3 and S2b edges. Changed or uncertain: S2 versus D2-R ordering across periods; day-60 D3 versus D2 direction versus validation; S2b versus S2a at day 60; universal monetary ranking of survival sources.
