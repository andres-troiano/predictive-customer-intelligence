# Customer Value Modeling: Remaining Recorded Payments

Subscription retention and customer economics are related but not interchangeable. A customer who survives the first acquisition episode may still generate little additional recorded payment activity; conversely, customers outside the first-episode survival risk set—because they have already churned, reactivated, or hold ambiguous landmark entitlement—may nevertheless contribute non-zero remaining payments through the monetary evaluation horizon. This chapter specifies how **Predictive Customer Intelligence** predicts remaining recorded eligible payments after early landmarks, how that objective connects to discrete-time survival models, and which model families implement direct, two-part, structured-renewal, and survival-marginalized approaches. Estimands, populations, and information rules are fixed in the [temporal evaluation protocol](evaluation_protocol.md); payment and population definitions appear in [data and analytical population](data_and_population.md); lifecycle semantics appear in [subscription lifecycle reconstruction](subscription_lifecycle.md). Survival estimation is described in [discrete-time survival modeling](survival_modeling.md). Quantitative comparisons appear in [Early Customer Value Prediction](../research/customer_value_results.md) and are contextualized against [survival modeling results](../research/survival_results.md).

## 1. Motivation and prediction target

### 1.1 Survival and money after early tenure

First-episode **discrete-time survival** models estimate the distribution of residual time until **effective** churn of the acquisition episode, conditional on inclusive-active entitlement at landmark age $L \in \{30, 60\}$ days after acquisition. That estimand answers a tenure question: among customers still observably in the original episode, how long until the episode ends?

**Customer value modeling** answers a complementary monetization question: among mature customers in the registration-aligned paid-acquisition population, what sum of **recorded eligible payments** will still be observed from the landmark date through acquisition age 180? Descriptive evidence ([retention analysis](../research/retention_analysis.md)) shows material reactivation and post-churn payment activity. A strong predictor of first churn by day 150 therefore cannot, by itself, recover total remaining payment mass through day 180. Conversely, customers who are **active without further payments** during the horizon contribute zero to the monetary target while still appearing “healthy” on entitlement-based status. Customers **outside** the survival risk set remain in the monetary population and may still pay.

The project therefore treats survival and monetary modeling as **aligned in landmarks and information availability** but **distinct in eligibility filters and targets**, as formalized in the evaluation protocol.

### 1.2 Notation and restricted-horizon value

Let $A$ denote acquisition date (first recorded eligible payment). Landmark age $L$ defines the landmark calendar date

$$
T = A + L
$$

(inclusive calendar arithmetic; see [subscription lifecycle](subscription_lifecycle.md)). For customer $i$, let $P_i(t)$ be cumulative recorded eligible payments from $A_i$ through calendar date $t$ (inclusive). The **observed** payments at the landmark are $P_i(T)$. The **primary monetary label** is remaining payments through acquisition age 180:

$$
Y_{i,L} = P_i(A_i + 180) - P_i(T).
$$

This is the sum over payments with transaction dates strictly after $T$ and on or before $A + 180$. For mature records,

$$
P_i(T) + Y_{i,L} = P_i(A_i + 180),
$$

the total restricted-horizon payment sum. Incomplete follow-up before $A + 180$ yields a **null** label, never a coerced zero.

A natural **decomposed** forecast at $T$ separates what is already known from what must be predicted:

$$
\widehat{V}_{i,L} = P_i(T) + \widehat{\mathbb{E}}\bigl[Y_{i,L} \mid X_{i,T}\bigr],
$$

where $X_{i,T}$ denotes features constructed only from information available on or before $T$. Model outputs in this project predict $\widehat{\mathbb{E}}[Y_{i,L} \mid X_{i,T}]$ (remaining payments), not $\widehat{V}$ directly; totals are formed in evaluation when comparing to $P(A+180)$.

### 1.3 Interpretation limits

The target $Y_{i,L}$ is a **restricted-horizon** sum of competition-record payments. It proxies observed monetization in the source files; it is **not** accounting revenue, cash, contribution margin, or unconstrained lifetime value ([data and population](data_and_population.md)). Claims about profitability or causal uplift from better predictions are out of scope.

## 2. Analytical populations

Monetary models are compared on prespecified **nested** populations at each landmark. All require **monetary maturity** ($A + 180$ ascertainable under the relevant observation end and fit/selection cutoffs) and a non-null remaining-payment label.

| ID | Definition |
|---|---|
| **F** | **Full mature monetary population**: all development customers with mature $Y_{i,L}$ at landmark $L$. Churned and reactivated customers are retained. |
| **R** | **Risk-set monetary population**: $F \cap \{\text{inclusive-active first-acquisition-episode risk set at } T\}$. Same eligibility as primary survival scoring ([evaluation protocol](evaluation_protocol.md)). |
| **S** | **Structured comparator population**: $R \cap \{\text{reliably observable 30-day plan at } T\}$ with no same-day plan ambiguity. |

Nesting **$S \subseteq R \subseteq F$** is intentional. Population $F$ supports **full-population** forecasts and hybrid routing. Population $R$ aligns monetary models that consume survival probabilities with the customers for whom those probabilities are defined. Population $S$ supports **structured** renewal approximations that freeze a 30-day billing rhythm observed at the landmark.

**Comparison implications.** Metrics on $R$ or $S$ are **conditional** estimands; a model scored only on $R$ must not be read as a marginal forecast over all payers. When contrasting models, they are scored on the **same** customers within each population cell. Improvements that come from comparing different subsets are composition effects, not evidence of superior prediction. Nested sums of squared-error improvements decompose additively across $S$ and $F \setminus S$ only when contrasts are defined consistently on $F$.

## 3. Historical means and direct regression

### 3.1 Historical-mean baselines

The simplest references are partition-specific training means of $Y_{i,L}$, applied as constants at scoring time:

- **B0**: mean on **F** (full mature monetary baseline).
- **B0-R**: mean on **R**.
- **B0-S**: mean on **S**.
- **B0-150**: mean on **S** of an auxiliary **H150 early** target (remaining recorded payments from $T$ through $A+150$ only). Used alongside structured H150 models; not interchangeable with H180 remaining payments.

Means are fit on **initial training** only and scored on **validation** under the protocol’s development partitions.

### 3.2 Ridge direct regressor (D1)

**Ridge remaining-payments regression** maps the shared point-in-time feature vector to $Y_{i,L}$ on **F** by squared error with L2 penalty. Hyperparameters are chosen by a fixed grid on validation **RMSE** among projected nonnegative predictions, with ties broken toward stronger regularization.

**Freeze rule.** Development selects a dimensionless penalty multiplier $\lambda$ per landmark. On **final refit** over initial training $\cup$ validation, the fitted ridge penalty is

$$
\alpha_{\mathrm{refit}} = n_{\mathrm{refit}} \cdot \lambda,
$$

where $n_{\mathrm{refit}}$ is the refit sample size. The multiplier $\lambda$ is frozen; $\alpha$ from the training fold alone is not reused after refit.

### 3.3 Gradient-boosted direct regressor (D2)

**HistGradientBoosting remaining-payments regression** uses the same feature contract and population **F**, with a prespecified 16-point grid over tree depth, leaf size, iteration count, and L2 regularization. Selection again uses validation RMSE on **projected nonnegative** predictions. This family captures nonlinear interactions and heavy-tailed payment amounts without an explicit renewal mechanism.

**D2-R** retrains the same architecture on **R** only. It provides a **direct** nonlinear comparator on the risk-set population against survival-marginalized models that also target $Y_{i,L}$ on $R$.

**D2-150** is the same boosting family on **S**, predicting the **H150 early** remainder $Y^{\mathrm{early}}_{i,L}$ (payments from $T$ through $A+150$). It isolates whether nonlinear direct regression beats structured renewal logic on a shorter, schedule-aligned horizon without extrapolating survival beyond validated H150 grids.

## 4. Two-part modeling (D3)

Remaining payments are **zero-inflated**: many customers have $Y_{i,L} = 0$ despite nonzero observed payments before $T$. **Two-part remaining-payments model** separates:

1. **Occurrence**: $\mathbb{P}(Y_{i,L} > 0 \mid X_{i,T})$ via gradient-boosted logistic classification on **F**.
2. **Positive amount**: $\mathbb{E}[Y_{i,L} \mid Y_{i,L} > 0, X_{i,T}]$ via gradient-boosted regression on training rows with $Y > 0$, using the same gradient-boosting grid as D2.

The point forecast is the product $\widehat{q}_i \widehat{m}_i$ with **no hard thresholding** on $\widehat{q}_i$. The explicit zero mass allows the model to down-weight customers unlikely to pay again even when entitlements remain active. Classifier and regressor use separate fitted preprocessors; positive-class probability extraction respects the fitted class order.

## 5. Structured monthly renewal approximation (S1, H150)

For customers in **S**, a **mechanistic H150 renewal model** approximates early remaining payments under a frozen billing schedule:

1. **Remaining entitlement** $r$ at $T$: calendar days until observable acquisition-episode expiration (zero if expiration falls on $T$).
2. **Renewal opportunities** on the discrete residual survival grid through H150: days $d_k = r + 30k$ with $0 \le d_k \le D$, where $D = 150 - L$ is the maximum residual day index shared with survival modeling.
3. **Price proxy** $p$: last recorded eligible payment amount at or before $T$ (day-zero observable).
4. **Survival-weighted opportunity count** $\widehat{N} = \sum_k \widehat{S}(d_k)$, where $\widehat{S}$ is a survival curve through residual day $D$.

The H150 early forecast is

$$
\widehat{Y}^{\mathrm{early}}_{i,L} = p_i \cdot \widehat{N}_i.
$$

Variants differ only in the survival source fed into $\widehat{S}$:

- **S1-KM**: landmark-conditional training Kaplan–Meier curve shared across customers.
- **S1-Temporal**: discrete-time logistic hazards using timing features only.
- **S1-Full**: discrete-time logistic hazards using the full feature set ([survival modeling](survival_modeling.md)).

**H150-only scope.** S1 targets payments through $A+150$, not H180. Survival inputs are never extrapolated beyond the validated H150 residual grid ($d \le D$). Structured H150 results inform mechanism and calibration of renewal logic; H180 comparisons use direct and marginalized families unless explicitly restricted to the early component.

Oracle diagnostics decompose S1 error into survival mis-weighting of renewal counts, schedule mismatch, and amount mismatch; magnitudes are reported in the results chapter, not here.

## 6. Survival-marginalized regression (S2a, S2b)

Structured S1 couples monetization to a single renewal count. **Survival-marginalized remaining-payments models** instead learn **conditional** remaining-payment means given discrete **survival scenarios**, then integrate those means with predicted survival probabilities—an application of the law of total expectation.

### 6.1 Terminal survival scenario (S2a)

Let $Z_i = \mathbf{1}\{U_i > D\}$ be the terminal event on the H150 residual grid: the customer survives without confirmed first effective churn through acquisition age 150. For each customer in **R**, gradient-boosted regression is fit on training rows with an **observed** scenario label $Z \in \{0,1\}$ derived from finalized survival labels under complete H150 development follow-up. The scenario indicator is a **categorical feature** at training time.

At **inference**, the model never conditions on realized future churn. Two counterfactual predictions are produced by forcing $Z=0$ and $Z=1$ through the feature pipeline:

$$
\widehat{m}_0(X) = \widehat{\mathbb{E}}[Y \mid X, Z=0], \qquad
\widehat{m}_1(X) = \widehat{\mathbb{E}}[Y \mid X, Z=1].
$$

Let $\widehat{s}_D = \widehat{\mathbb{P}}(U > D \mid X)$ from a survival model (primary: **Full** discrete-time logistic survival). The marginalized H180 forecast is

$$
\widehat{Y}_i = (1 - \widehat{s}_{D,i}) \, \widehat{m}_0(X_i) + \widehat{s}_{D,i} \, \widehat{m}_1(X_i).
$$

Weights $(1-\widehat{s}_D, \widehat{s}_D)$ coincide with terminal survival probabilities on the primary grid.

### 6.2 Multi-interval churn-time scenarios (S2b)

**S2b** refines the terminal split into **interval churn-time scenarios** $k = 1,\ldots,K$ on the residual day line ($K=5$ at L30, $K=4$ at L60). Training uses observed interval labels from residual churn time $U$. One boosted regressor learns $Y$ with scenario $k$ encoded as a categorical feature.

Inference assigns interval weights $\widehat{\pi}_{ik} = \widehat{\mathbb{P}}(U \text{ falls in interval } k \mid X_i)$ from the same survival curve $\widehat{S}$:

$$
\widehat{\pi}_{i1} = 1 - \widehat{S}(d_1), \quad
\widehat{\pi}_{ik} = \widehat{S}(d_{k-1}) - \widehat{S}(d_k), \quad
\widehat{\pi}_{iK} = \widehat{S}(d_{K-1}),
$$

for prespecified boundary days aligned with the S2b partition (0–30, 31–60, … through $D$). The forecast is $\widehat{Y}_i = \sum_k \widehat{\pi}_{ik} \, \widehat{m}_k(X_i)$ with each $\widehat{m}_k$ obtained by fixing scenario $k$ at inference.

### 6.3 H150 scenarios supporting H180 money

Survival curves are estimated only through H150 ($d \le D$). S2 weights therefore describe uncertainty about **first-episode churn timing inside the validated window**, not extrapolated tail risk between days 150 and 180. Remaining payments through H180 can still be large when churn is late in the window or when plan changes and reactivation occur; the marginalized regressors learn those patterns in $\widehat{m}_k$ from realized $Y$ without extending $\widehat{S}$ beyond $D$.

**Never use realized scenarios at inference.** Observed $Z$ or $k$ are label construction devices on training data and diagnostic strata on validation labels. Scoring paths that inject realized future churn into features constitute leakage ([evaluation protocol](evaluation_protocol.md)).

Sensitivity analyses swap survival inputs for **Temporal** timing-only models or **KM** baselines while holding fixed the conditional regressors; these are secondary to **Full**-weighted operational models.

## 7. Hybrid full-population forecaster

Many customers in **F** are not in **R** at $T$ but still require a remaining-payment estimate for cohort planning. The **hybrid forecaster** routes by observable eligibility:

- On **$R$**: use marginalized **S2a** or **S2b** forecasts (Full survival weights).
- On **$F \setminus R$**: use **D2** trained on **F** (same scored D2 predictions as the full direct model).

Variants are denoted **Hybrid-S2a** and **Hybrid-S2b** according to the survival-marginalized branch.

**Purpose.** The hybrid is the operational **full-population** predictor: one score per mature customer at $(\texttt{msno}, L)$ without dropping churned or reactivated members.

**Routing identity (squared error).** Let $n_F$ and $n_R$ be population sizes. Writing $\mathrm{SSE}_P(\cdot)$ for sum of squared errors on population $P$,

$$
\mathrm{SSE}_F(\text{Hybrid}) - \mathrm{SSE}_F(\text{D2})
= \frac{n_R}{n_F}\Bigl(\mathrm{SSE}_R(\text{S2}) - \mathrm{SSE}_R(\text{D2-on-}R)\Bigr),
$$

where **D2-on-$R$** denotes restricting D2’s **F**-trained predictions to $R$ for the contrast on the right-hand side. The identity holds for squared error, **not** for RMSE averaged across populations of different sizes. Interpreting hybrid gains requires checking both the risk-set contrast and the share $n_R/n_F$.

## 8. Error propagation and objective mismatch

Survival-marginalized forecasts combine **probability weights** $\widehat{\pi}$ (or $\widehat{s}_D$) with **conditional monetary surfaces** $\widehat{m}$. For a fixed survival scenario $z$ (or interval vector), write the oracle conditional mean $m^\ast(X,z) = \mathbb{E}[Y \mid X, z]$ and decompose the total error for source $j$:

$$
\widehat{Y}_j - Y = \underbrace{(\widehat{\pi}_j - z^\ast) \cdot g(X)}_{\text{probability-induced}} + \underbrace{m^\ast(X,z^\ast) - Y}_{\text{monetary scenario}},
$$

where $g(X) = m_1(X) - m_0(X)$ in S2a and the analogous contrast vector in S2b, and $z^\ast$ denotes the realized scenario indicator(s) on evaluation labels.

Squaring and averaging yields a **variance-like** decomposition on a fixed evaluation sample:

$$
\mathrm{MSE} = \mathbb{E}[e_{\mathrm{prob}}^2] + \mathbb{E}[e_{\mathrm{mon}}^2] + 2\,\mathbb{E}[e_{\mathrm{prob}}\, e_{\mathrm{mon}}],
$$

with $e_{\mathrm{prob}}$ and $e_{\mathrm{mon}}$ the two components above. Comparing two survival inputs (e.g., Full versus Temporal) on a fixed S2 regressor gives

$$
\mathrm{MSE}_F - \mathrm{MSE}_T
= \mathbb{E}[(e_{\mathrm{prob}}^{(F)})^2 - (e_{\mathrm{prob}}^{(T)})^2]
+ 2\,\mathbb{E}\bigl[e_{\mathrm{mon}}\,(e_{\mathrm{prob}}^{(F)} - e_{\mathrm{prob}}^{(T)})\bigr].
$$

**Why better survival need not improve monetary MSE.** Survival model selection optimizes **proper scoring rules on survival indicators** (Mean Daily Brier on $\widehat{S}(d)$), not remaining-payment RMSE. A curve can improve churn ranking while mis-estimating $\widehat{s}_D$ in regions where $|g(X)|$ is large, inflating $e_{\mathrm{prob}}$. Conversely, monetary MSE can improve when probability errors **compensate** monetary errors through a negative cross term—an empirical pattern on a finite sample, not evidence that errors are **population-orthogonal**.

Under idealized conditions—true conditional expectations, shared information sets for weights and regressors, and evaluation on the same population measure—the cross term vanishes by the orthogonality of $L_2$ projection errors. Fitted models, feature-set differences between survival and monetary towers, distribution shift, and sampling noise all break that identity in practice. Empirical cross terms are diagnostic; they do not, by themselves, identify which tower caused a change.

The two-part model D3 illustrates a related decoupling: occurrence and positive-amount errors multiply, so calibration improvements on $\mathbb{P}(Y>0)$ need not align with survival calibration at H150.

## 9. Modeling conventions

**Point-in-time features only.** Predictors use transactions and lifecycle fields with transaction or confirmation dates on or before $T$. Identifiers, undated demographics, retrospective quality flags, and future outcomes are excluded ([evaluation protocol](evaluation_protocol.md), [data and population](data_and_population.md)).

**Selection on development data.** Hyperparameters for ridge, gradient boosting, two-part components, and scenario regressors are chosen on **validation** under chronological partitions. **Held-out** acquisitions are reserved for final evaluation; they do not enter selection or protocol changes.

**Frozen hyperparameters after selection.** Winning grid indices, ridge $\lambda$, and survival regularization (for external survival inputs) are frozen for refit. Refit concatenates initial training and validation before held-out scoring.

**Nonnegative projection.** Raw regression outputs may be negative because squared-error loss is indifferent to sign below zero. **Scored** monetary predictions apply a nonnegative projection before metrics and persistence. Projection affects evaluation means and is logged as a diagnostic.

**Primary survival source.** Operational S2 and Hybrid models default to **Full** discrete-time logistic survival matrices aligned per $(\texttt{msno}, L)$. **Temporal** (timing-only) and **KM** inputs are prespecified sensitivities, not parallel primary estimators.

**Temporal and KM sensitivities.** Secondary runs swap survival inputs while retaining frozen S2 regressors. Interpretation treats them as **stress tests** of probability-induced error, not as independent confirmation of Full survival superiority on monetary metrics.

**Metrics.** Monetary development metrics include individual MAE/RMSE, signed mean error, cohort totals, and paired landmark comparisons on identical customer sets. Final metric reporting and bootstrap protocols accompany the results chapter ([customer value results](../research/customer_value_results.md)).

---

**Summary.** Customer value models predict mature **remaining recorded eligible payments** through H180 after landmarks L30 and L60, using nested populations $S \subseteq R \subseteq F$. Direct ridge and gradient-boosted regressors, a two-part occurrence–amount model, a structured H150 renewal approximation, and survival-marginalized scenario regressors form a graded family from naive means to full survival integration; a hybrid routes risk-set customers through S2 and the complement through D2 for full-population scoring. Survival and monetary objectives share information rules but diverge in estimand and error geometry—so survival gains must be validated on monetary metrics rather than assumed.