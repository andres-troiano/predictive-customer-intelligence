# Customer Value Modeling: Remaining Recorded Payments

Consider a prepaid monthly plan. At day 30 after acquisition, the customer still has unused entitlement and may renew, switch plans, or stop paying. At day 60 the remaining payment window through day 180 is shorter, but an extra month of history is observed. Separately, a customer who already left the first subscription episode can reactivate and generate further recorded payments—so first-episode survival alone does not determine restricted-horizon monetization.

This chapter specifies how remaining recorded eligible payments are predicted after early landmarks, how those forecasts connect to discrete-time survival models, and which model families implement direct, two-part, structured-renewal, and survival-marginalized approaches.

Related reading: [evaluation protocol](evaluation_protocol.md), [data and population](data_and_population.md), [subscription lifecycle](subscription_lifecycle.md), [survival modeling](survival_modeling.md), [customer value results](../research/customer_value_results.md), [survival results](../research/survival_results.md).

## Motivation and prediction target

First-episode discrete-time survival estimates residual time until **effective** churn of the acquisition episode among customers still observably entitled at landmark age \(L \in \{30,60\}\). Customer-value modeling asks a different question: among **mature** customers, what sum of recorded eligible payments arrives **after** the landmark through acquisition age 180?

A customer may remain entitled without further payments (zero remaining target). A customer outside the first-episode risk set—already churned, reactivated, or with unresolved entitlement—may still pay. Descriptive retention evidence documents post-churn payments and reactivation ([retention analysis](../research/retention_analysis.md)).

### Notation

Let \(A\) be acquisition date (first recorded eligible payment) and \(T = A + L\) the landmark date (inclusive calendar arithmetic). Let \(P(t)\) be cumulative recorded eligible payments from \(A\) through date \(t\) inclusive. The primary label is remaining payments on the half-open payment window **\((T,\,A+180]\)**:

\[
Y_L = P(A+180) - P(T).
\]

Incomplete follow-up before \(A+180\) yields a **null** label, never a coerced zero. Restricted-horizon value is \(V = P(T) + Y_L\). Models predict \(\widehat{\mathbb{E}}[Y_L \mid X_T]\); totals use \(P(T) + \widehat Y\) when needed.

The auxiliary early target on **\((T,\,A+150]\)** is denoted \(Y^{\mathrm{early}}\) and is used only with structured H150 models.

Residual effective churn time \(U\) is measured in residual days from \(T\) on the H150 grid \(0,\ldots,D\) with \(D = 150 - L\). **Effective** event day differs from **confirmation** after the 30-day grace period ([lifecycle](subscription_lifecycle.md)).

## Populations

All monetary evaluation requires maturity and a usable \(Y_L\) within the relevant partition (development or held-out). Population membership is defined **within each partition**.

| Symbol | Definition |
|---|---|
| \(\mathrm{F}\) | Full mature monetary population in the partition |
| \(\mathrm{R}\) | \(\mathrm{F}\) ∩ inclusive-active first-episode survival risk set at \(T\) |
| \(\mathrm{S}\) | \(\mathrm{R}\) ∩ unambiguous observable 30-day plan at \(T\) |

Nesting \(\mathrm{S} \subseteq \mathrm{R} \subseteq \mathrm{F}\). Administrative eligibility for inference (risk-set and plan flags at \(T\)) is distinct from label reconciliation at scoring (maturity and non-null \(Y_L\)).

Observable \(\mathrm{R}\)/\(\mathrm{S}\) eligibility and remaining entitlement \(r\) are **prediction-time** information. Subsequent plan or price changes after \(T\) are **not**.

## Historical means and direct regression

### Historical means

Development baselines use training-partition means of \(Y_L\). Final held-out scoring uses **observation-weighted** means refit on initial train ∪ validation (pooled historical means for \(\mathrm{B0}\), \(\mathrm{B0}\text{-}\mathrm{R}\), \(\mathrm{B0}\text{-}\mathrm{S}\), and \(\mathrm{B0}\text{-}150\)). Skill uses these frozen baselines, never the held-out mean.

### Ridge (D1)

L2-penalized linear regression on \(\mathrm{F}\). Development selects a dimensionless multiplier \(\lambda\); final refit uses \(\alpha_{\mathrm{refit}} = n_{\mathrm{refit}}\cdot\lambda\) with \(\lambda\) frozen.

### Histogram gradient boosting (D2)

Direct regression on \(\mathrm{F}\) with a **16-point** grid over `max_iter` ∈ {100,300}, `max_leaf_nodes` ∈ {7,31}, `min_samples_leaf` ∈ {50,200}, and `l2_regularization` ∈ {0,10}. Selection uses projected validation RMSE. The grid uses **`max_leaf_nodes`**, not `max_depth`. Squared-error boosting is a flexible nonlinear regressor; it does **not** explicitly model a heavy-tailed distribution.

**D2-R** retrains the same architecture on \(\mathrm{R}\) only. **D2-on-\(\mathrm{R}\)** means the \(\mathrm{F}\)-trained D2 predictions **restricted** to \(\mathrm{R}\) (not a separate fit). These two must not be confused.

**D2-150** predicts \(Y^{\mathrm{early}}\) on \(\mathrm{S}\).

## Two-part model (D3)

Occurrence \(\widehat q = \widehat{\mathbb{P}}(Y_L>0\mid X_T)\) (gradient-boosted classifier) times a positive-amount regressor \(\widehat m\) fit on \(Y_L>0\). The product \(\widehat q\,\widehat m\) is used **without** thresholding \(\widehat q\). The amount regressor’s raw output is projected to nonnegative values before multiplication; the product is then nonnegative when \(\widehat q\ge 0\).

With \(I=\mathbf{1}\{Y>0\}\), the implemented signed-error identity is

\[
\widehat q\,\widehat m - Y = (\widehat q - I)\,\widehat m + I\,(\widehat m - Y).
\]

Occurrence and amount components therefore add in signed error; they do not simply “multiply as independent error factors.”

## Structured renewal (S1, H150)

On \(\mathrm{S}\), a frozen 30-day schedule from remaining entitlement \(r\) defines renewal **opportunities** at residual days \(d_k = r + 30k\) for integers \(k\ge 0\) with \(0\le d_k\le D\). Day index 0 is included when \(r=0\): a scheduled opportunity can fall on the landmark residual day even though the **payment** target \(Y^{\mathrm{early}}\) excludes transactions dated \(T\). Opportunities and payment transactions are different objects.

Price proxy \(p\) is the last eligible payment amount on or before \(T\). Survival-weighted opportunity count \(\widehat N = \sum_k \widehat S(d_k)\) yields \(\widehat Y^{\mathrm{early}} = p\cdot\widehat N\). Sources: KM, Temporal, Full. No survival extrapolation beyond H150.

## Survival-marginalized regression (S2a, S2b)

Each landmark fits **one pooled** histogram gradient-boosting regressor with a **scenario feature**, producing **scenario-specific predictions** (not causal counterfactuals).

### S2a (binary terminal scenarios)

Let \(Z=\mathbf{1}\{U>D\}\) (survives H150 without confirmed first effective churn). Training includes observed \(Z\) as a categorical feature. At inference, predictions \(\widehat m_0(X)\) and \(\widehat m_1(X)\) are formed by setting the scenario feature to 0 and 1. With \(\widehat s=\widehat{\mathbb{P}}(U>D\mid X)\) from a survival source,

\[
\widehat Y = (1-\widehat s)\,\widehat m_0 + \widehat s\,\widehat m_1.
\]

**Projection.** Scenario amount predictions are projected with \(\max(0,\cdot)\) **before** marginalization. The mixture of nonnegative amounts is nonnegative; recorded monetary metrics for S2 use these constructed predictions. Reconstruction of frozen S2 predictions from stored scenario amounts and weights matches evaluation frames within tight numerical tolerance.

### S2b (interval scenarios)

Inclusive residual-day intervals and a terminal survivor category (\(K=5\) at L30, \(K=4\) at L60):

| Landmark | \(k=1\) | \(k=2\) | \(k=3\) | \(k=4\) | \(k=5\) |
|---|---|---|---|---|---|
| L30 | \(U\in[0,30]\) | \([31,60]\) | \([61,90]\) | \([91,120]\) | event-free through \(D=120\) (or \(U>120\)) |
| L60 | \(U\in[0,30]\) | \([31,60]\) | \([61,90]\) | event-free through \(D=90\) (or \(U>90\)) | — |

Weights from \(\widehat S\): \(\widehat\pi_1=1-\widehat S(30)\), interior differences \(\widehat S(d_{k-1})-\widehat S(d_k)\), terminal weight \(\widehat S(D)\). Forecast \(\widehat Y=\sum_k \widehat\pi_k\,\widehat m_k\) with each \(\widehat m_k\) projected before mixing. Realized scenarios are never used at inference.

H150 scenario weights support H180 remaining-payment prediction without extrapolating survival beyond \(D\).

## Hybrid full-population routing

**Hybrid-S2a / Hybrid-S2b:** on \(\mathrm{R}\) use S2 (Full weights); on \(\mathrm{F}\setminus\mathrm{R}\) use \(\mathrm{F}\)-trained D2.

Define \(\Delta\) as Hybrid − D2 on \(\mathrm{F}\), and S2 − **D2-on-\(\mathrm{R}\)** on \(\mathrm{R}\) (same \(\mathrm{F}\)-trained D2 restricted to \(\mathrm{R}\)). Predictions coincide outside \(\mathrm{R}\), so with SSE denoting a sum of squared errors,

\[
\Delta\mathrm{SSE}_{\mathrm{F}} = \Delta\mathrm{SSE}_{\mathrm{R}},
\qquad
\Delta\mathrm{MSE}_{\mathrm{F}} = \frac{n_{\mathrm{R}}}{n_{\mathrm{F}}}\,\Delta\mathrm{MSE}_{\mathrm{R}}.
\]

There is **no** analogous simple multiplier for \(\Delta\mathrm{RMSE}\). Improvement as comparator SSE minus candidate SSE is positive when the candidate wins; sign conventions must stay consistent. On held-out L60, Hybrid-S2a versus D2 yields an SSE improvement of about \(7.84\times 10^{7}\) NTD² on \(\mathrm{F}\) and the same value on \(\mathrm{R}\) under this identity.

## Survival-to-monetary error decomposition

For customer \(i\) and survival source \(j\), let \(\mathbf{z}_i\) be the one-hot **realized** scenario used only retrospectively, \(\widehat{\mathbf{m}}_i\) the vector of **fitted** scenario amounts (after nonnegative projection), and \(\widehat{\boldsymbol\pi}_{ij}\) the scenario weights from source \(j\). With the same fitted amounts across sources,

\begin{align}
\widehat y_{ij} &= \widehat{\boldsymbol\pi}_{ij}^\top \widehat{\mathbf{m}}_i, \\
e_{\mathrm{prob},ij} &= (\widehat{\boldsymbol\pi}_{ij}-\mathbf{z}_i)^\top \widehat{\mathbf{m}}_i, \\
e_{\mathrm{mon},i} &= \mathbf{z}_i^\top \widehat{\mathbf{m}}_i - y_i, \\
\widehat y_{ij}-y_i &= e_{\mathrm{prob},ij}+e_{\mathrm{mon},i}.
\end{align}

For binary S2a with \(\widehat s\) and \(\widehat g=\widehat m_1-\widehat m_0\),

\[
e_{\mathrm{prob}}=(\widehat s-Z)\,\widehat g.
\]

This is a **realized, monetarily weighted probability residual**, not an error against an unknown true probability or true conditional mean. Archived reconstruction residuals for held-out S2 frames are consistent with this raw (pre–any further scoring) identity at machine precision.

Empirical MSE on a fixed sample:

\[
\mathrm{MSE}_j
=
\overline{e_{\mathrm{prob},j}^2}
+
\overline{e_{\mathrm{mon}}^2}
+
2\,\overline{e_{\mathrm{prob},j}\,e_{\mathrm{mon}}}.
\]

Full-minus-Temporal (same fitted amounts) decomposes as

\[
\Delta\mathrm{MSE}
=
\overline{e_{\mathrm{prob},\mathrm{Full}}^2-e_{\mathrm{prob},\mathrm{Temp}}^2}
+
2\,\overline{e_{\mathrm{mon}}(e_{\mathrm{prob},\mathrm{Full}}-e_{\mathrm{prob},\mathrm{Temp}})}.
\]

The second term can change sign across periods even when both individual cross terms are positive. Survival hazards are fit by penalized logistic likelihood; selection and reporting often use Brier scores—distinct from monetary MSE.

**Population orthogonality** is separate. If the monetary term used the true conditional expectation given the realized scenario and the information that makes the probability-induced term measurable, then \(\mathbb{E}[e_{\mathrm{prob}} e_{\mathrm{mon}}]=0\) under the evaluation distribution. Fitted means and finite samples provide no such guarantee.

## Modeling conventions

- Point-in-time features only at \(T\).
- Hyperparameters selected on development validation; frozen for pooled refit before held-out scoring.
- **Raw** vs **scored** predictions: D1/D2 apply \(\max(0,\cdot)\) to the final remaining-payment output for scored metrics. S2/S1/Hybrid construct nonnegative forecasts by projecting scenario or schedule components as implemented above. For \(y\ge 0\), projecting a negative prediction to zero weakly decreases squared error on that observation.
- Primary survival source for operational S2/Hybrid: Full; Temporal and KM are sensitivities.

**Summary.** Nested populations \(\mathrm{S}\subseteq\mathrm{R}\subseteq\mathrm{F}\) support graded remaining-payment models through H180. Hybrid routing and survival-to-money decompositions have exact finite-sample identities under the fitted (projected) scenario amounts; survival probability scores need not improve monetary MSE.
