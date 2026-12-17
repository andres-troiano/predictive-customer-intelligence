# Discrete-Time Survival Modeling for Subscription Churn

At 30 and 60 days after acquisition, we estimate the probability that a customer remains in the original acquisition-episode tenure through each subsequent residual day up to acquisition age 150. Predictions use only information available at the landmark date, among customers who are observably entitled in that episode under the inclusive-active risk set. Evaluation rules appear in the [temporal evaluation protocol](evaluation_protocol.md); lifecycle definitions appear in [subscription lifecycle reconstruction](subscription_lifecycle.md). Quantitative results—including final held-out evaluation—appear in [Predicting Subscription Churn with Discrete-Time Survival Models](../research/survival_results.md). Downstream monetary uses of survival probabilities are specified in [Customer Value Modeling](customer_value_modeling.md).

The estimator used for current scientific results is an L2-regularized discrete-time logistic hazard model optimized with L-BFGS-B under a reduced parameterization that removes constant columns while preserving the intended regularization geometry.

## 1. Prediction problem

After early tenure landmarks (30 or 60 days from acquisition), the project predicts the distribution of residual time until first effective churn of the acquisition episode, among customers still observably entitled in that episode.

Survival curves support:

- Risk ranking for retention prioritization.
- Temporal calibration assessment.
- Structured renewal approximations and survival-conditioned monetary prediction, which require survival or renewal probabilities rather than a single fixed-horizon class label ([customer value modeling](customer_value_modeling.md)).

Fixed-horizon classification at one day (for example “churn by day 150”) discards intermediate timing. Discrete-time hazards retain daily structure aligned with calendar-day records and billing-cycle concentration of events.

## 2. Discrete event-time notation

For customer $i$ at a fixed landmark, let $U_i$ denote **residual** time to first effective churn (integer days, inclusive index).

Define the conditional hazard and survival functions:

$$
h_i(d)
=
\mathbb{P}(U_i = d \mid U_i \ge d,\ X_i),
\qquad
S_i(d)
=
\mathbb{P}(U_i > d \mid X_i),
$$

with the convention

$$
S_i(-1) = 1.
$$

Day $d = 0$ is a valid event time when effective churn falls on the landmark date.

Residual grids used in this project:

| Landmark | Residual days modeled | Acquisition ages covered through H150 |
|---|---|---|
| L30 | $d = 0,\ldots,120$ | 30 through 150 |
| L60 | $d = 0,\ldots,90$ | 60 through 150 |

Let $r_i$ denote **remaining entitlement** at the landmark: the difference in calendar days between the observable acquisition-episode expiration date at landmark $T$ and $T$ itself. Thus $r_i = 0$ corresponds to expiration on the landmark date. When the expiration date is missing or the customer is not observably active in the acquisition episode, $r_i$ is treated as missing for feature construction.

## 3. Hazard and survival reconstruction

Under the discrete-time factorization,

$$
S_i(d)
=
\prod_{j=0}^{d}
\bigl(1 - h_i(j)\bigr),
$$

and the unconditional event probability on day $d$ is

$$
\mathbb{P}(U_i = d \mid X_i)
=
S_i(d-1)\, h_i(d).
$$

Cumulative churn probability through day $d$ is $1 - S_i(d)$. Hazards are conditional on survival to the day; they are not themselves unconditional daily event probabilities.

Implementation reconstructs $\widehat S_i$ from predicted hazards with numerical checks for monotonicity, bounds in $[0,1]$, and reconciliation of event probability mass.

## 4. Kaplan–Meier baseline

### 4.1 Landmark-conditional daily KM

On the training risk set, for each residual day $d$, let $n_d$ be the number still at risk and $e_d$ the number of events on day $d$. The discrete product-limit estimator uses

$$
\widehat S_{\mathrm{KM}}(-1)=1,
\qquad
\widehat h_{\mathrm{KM}}(d)=\frac{e_d}{n_d},
\qquad
\widehat S_{\mathrm{KM}}(d)
=
\prod_{j=0}^{d}
\bigl(1-\widehat h_{\mathrm{KM}}(j)\bigr),
$$

so $\widehat S_{\mathrm{KM}}(d)=\widehat{\mathbb{P}}(U>d)$. Day-zero events enter the first step. Events are ordered before end-of-day censoring on the same day under the project’s discrete convention.

KM is fit on **initial training only**. For each landmark, the resulting single time-varying training-derived survival curve is then shared by all validation customers as a nonparametric reference. It is not an individual-level model.

### 4.2 Descriptive versus predictive KM

Acquisition-anchored descriptive KM curves (cohort analysis) and landmark-conditional predictive KM benchmarks answer different questions. Modeling evaluation uses the landmark-conditional train-only KM described above.

## 5. Person-period likelihood

### 5.1 Expansion rule and outcome usability

Each **usable** training customer contributes Bernoulli person-day rows until the observed residual event day or the last ascertainable event-free day:

- **Confirmed event on day $k$:** outcomes $0$ on days $0,\ldots,k-1$, outcome $1$ on day $k$, then stop.
- **Event-free or right-censored through inclusive day $k$:** outcomes $0$ on days $0,\ldots,k$.

Outcome construction under observation cutoff $C_{\mathrm{obs}}$ distinguishes several cases ([lifecycle chapter](subscription_lifecycle.md)):

| Case | Treatment |
|---|---|
| Hard unresolved history (unresolved acquisition anchor or invalid-expiration episode status) | Entire customer–landmark excluded (`outcome_usable = false`); not scored and not expanded |
| Confirmed effective churn with confirmation date $\le C_{\mathrm{obs}}$ and residual duration in $0,\ldots,D$ | Usable event at that residual day |
| Effective churn inside the residual window but still unconfirmed at $C_{\mathrm{obs}}$ (including some incomplete-grace cases) | If a positive event-free interval exists before the prospective effective date, usable **right-censored** observation through the last ascertainable event-free day; otherwise excluded (no positive follow-up) |
| No confirmed residual event, and H150 is fully ascertainable under $C_{\mathrm{obs}}$ | Usable event-free through day $D$ |
| No confirmed residual event, but follow-up ends before H150 | Usable right-censored observation through the last day permitted by the effective-event cutoff $\min(A+150,\ C_{\mathrm{obs}}-G)$ |

Exclusion of an entire customer–landmark is therefore distinct from censoring at the last ascertainable event-free day. Incomplete grace is **not** treated as known event-free survival through confirmation; when usable, it contributes only through the censored (event-free) product above.

Under the approved historical development cutoffs, every eligible initial-training and validation customer in the inclusive-active risk sets has complete H150 follow-up: usable outcomes are only confirmed events or event-free-through-H150 records (no early or unconfirmed censoring in those cohorts). The general right-censoring rules above remain part of the labeling contract for other cutoffs or populations.

For the discrete-time likelihood with right-censored person-period rows, the standard working assumption is that, conditional on covariates observable at the landmark, censoring is independent of residual event time (non-informative censoring given $X$).

### 5.2 Synthetic illustration

| Customer | Event? | Residual duration | Person-day $(d,y)$ rows |
|---|---|---:|---|
| A | Yes | 2 | $(0,0),\ (1,0),\ (2,1)$ |
| B | No | 2 | $(0,0),\ (1,0),\ (2,0)$ |
| C | Yes | 0 | $(0,1)$ |

### 5.3 Likelihood factorization

For an event at day $k$,

$$
\mathbb{P}(U=k\mid X)
=
\Biggl(\prod_{j=0}^{k-1}(1-h(j))\Biggr) h(k),
$$

and for event-free through day $k$,

$$
\mathbb{P}(U>k\mid X)
=
\prod_{j=0}^{k}(1-h(j)).
$$

Taking logarithms yields a sum of Bernoulli log-likelihood contributions with success probabilities $h(d)$. Under the observation rules above, maximizing this unpenalized discrete-time survival likelihood is therefore equivalent to maximizing the Bernoulli log-likelihood on the person-period table (equivalently, minimizing binary cross-entropy). The factorization uses **conditional** event probabilities. Arbitrary class balancing or duration-based customer reweighting would change the intended likelihood and is not used.

The estimator actually optimized adds L2 regularization on the slope coefficients (Section 8); that penalized objective is distinct from the unpenalized survival likelihood above.

## 6. Logistic hazard specification

### 6.1 Linear predictor

$$
\operatorname{logit}\bigl(h_i(d)\bigr)
=
\alpha_d
+
\beta^\top X_i
+
\gamma^\top Z_i(d).
$$

- $\alpha_d$: flexible residual-day effects (categorical encoding; day 0 as reference).
- $X_i$: static customer-level covariates observable at the landmark.
- $Z_i(d)$: deterministic functions of residual day and landmark-observable remaining entitlement $r_i$ (before / on / after known expiration).

Discrete-time logistic models are appropriate here because observations are calendar-day resolved, events concentrate near billing boundaries, and duration-zero events must be represented explicitly. This choice does not claim that continuous-time or Cox models are theoretically invalid; those alternatives are simply not the estimator used in this study.

### 6.2 Nested specifications

| Model | Role |
|---|---|
| Kaplan–Meier | Nonparametric landmark-conditional reference |
| Logistic Temporal | Residual time + entitlement timing only |
| Logistic Full | Temporal block plus plan, payment, and history features |

| Feature group | Temporal | Full |
|---|---|---|
| Residual-day indicators | ✓ | ✓ |
| Remaining entitlement (scaled) + knownness | ✓ | ✓ |
| Before / equals / after expiration indicators | ✓ | ✓ |
| Plan days / list price / auto-renew / plan ambiguity | | ✓ |
| Cumulative payments, counts, recency | | ✓ |
| Cancel and renewal-like counts; observable plan change | | ✓ |
| Registration-to-acquisition delay | | ✓ |

Future expiration updates and realized future renewals are excluded from $X_i$ and $Z_i(d)$. The model **permits nonzero hazard before** the currently known expiration (no deterministic structural zero for $d < r_i$), because future cancels can shorten entitlement and because empirical risk before the nominal expiration date is not identically zero.

## 7. Preprocessing

Static covariates for Logistic Full are preprocessed with transforms fit on **unique training customers** (not duration-weighted person-days):

- **Numeric:** median imputation, missingness indicators, and standardization (train mean/scale). Near-constant numeric columns after imputation are excluded from the scaled channel while their missingness indicators are retained.
- **Boolean:** missingness indicators plus binary codes (`False` filled for the value channel when missing).
- **Categorical** (e.g. `observable_plan_days`): levels with fewer than 50 training customers are collapsed into a shared `__OTHER__` column; missing values use a dedicated `__NA__` column; previously unseen validation levels also map to `__OTHER__` (there is no separate unseen-only column).
- **Remaining entitlement** in the temporal block: train mean/scale of the filled $r$ channel with an `r_known` indicator; missing $r$ is filled at the train mean for the scaled channel only.

Person-period matrices are sparse. Temporal features are constructed per residual day at design time. Preprocessing parameters are fit on training customers only and applied unchanged to validation prediction grids.

During optimization, constant (all-ones or all-zero) design columns may be dropped under a reduced parameterization and restored with zero coefficients afterward (Section 8); this is distinct from the train-time exclusion of near-constant numeric predictors above.

## 8. Optimization and regularization

### 8.1 Objective

Let $z_i = x_i^\top w + b$ over person-period rows. The unpenalized Bernoulli (equivalently discrete-time survival) negative log-likelihood contribution is $\operatorname{logaddexp}(0,z_i) - y_i z_i$. The **penalized** objective actually minimized is

$$
J(w,b)
=
\sum_i
\bigl[\operatorname{logaddexp}(0,z_i) - y_i z_i\bigr]
+
\frac{\|w\|_2^2}{2C},
$$

with **unpenalized** intercept $b$ and L2 penalty only on $w$. Here $C > 0$ is the inverse regularization strength (not the observation cutoff $C_{\mathrm{obs}}$). Equivalently, sklearn’s mean objective scales both terms by $1/n$.

### 8.2 Solver

- Optimizer: **L-BFGS-B** with analytical gradients, float64 arithmetic.
- Reduced parameterization: drop all-ones columns (notably `r_known` when identically one) and all-zero columns; map coefficients back to the full feature list with zeros in dropped positions. This preserves the L2 geometry of the original design at the optimum.
- Stationarity checks: finite objective/gradients; intercept gradient relative to event count; feature-gradient infinity norm; near-zero restored `r_known` coefficient; training event balance.
- Warm start: ascending path over $C$ **within** this regularization grid only (no dependence on historical fitted objects).

Regularization grid:

$$
C \in \{0.001,\ 0.01,\ 0.1,\ 1.0\}.
$$

Selection: lowest validation MeanDailyBrier; ties → smaller $C$.

The historical investigation that motivated this corrected procedure is documented in [Numerical Optimization and Convergence Diagnostics](../appendices/numerical_optimization.md). That history is not required to reproduce the primary pipeline.

## 9. Prediction and evaluation

### 9.1 Individual curves

For each scored customer and specification, the model predicts hazards on the **full** residual grid $0,\ldots,D$ independently of realized outcomes, then maps hazards to survival. Customers are ordered and joined by explicit identifiers (`msno` within landmark), not by implicit row position. Held-out scoring uses the same outcome-blind residual grid after the pooled final refit ([evaluation protocol](evaluation_protocol.md)).

### 9.2 Scores

With complete H150 follow-up in development cohorts, let $Y_i(d)=\mathbf{1}\{U_i > d\}$ under the project’s event/censor conventions. Daily Brier, MeanDailyBrier (including the $D+1$ denominator), skill versus KM, horizon ROC AUC, calibration gaps, reliability/ECE, risk capture, and paired customer-level bootstrap are defined in the [evaluation protocol](evaluation_protocol.md).

Ordinary Brier scores are valid here because development status through H150 is known under the historical cutoffs. This does **not** imply that censoring-aware scoring is unnecessary for other populations, cutoffs, or longer horizons.

## 10. Model limitations

- Additive log-odds structure with time-constant customer-feature effects (beyond explicit $d$-vs-$r_i$ indicators).
- Limited representation of future billing-cycle and plan-transition dynamics.
- Many customers share identical observed feature patterns, which restricts the model’s ability to distinguish customers within those groups. Observed calibration errors among tied groups are an empirical finding; identical patterns do not by themselves imply miscalibration.
- Temporal composition shifts between training and validation acquisition windows.
- Discrimination can improve while absolute probabilities remain miscalibrated.
- First-episode survival is not a complete model of remaining payments under reactivation and plan change; monetary models must confront that gap explicitly. Empirical magnitudes are reported in [Predicting Subscription Churn with Discrete-Time Survival Models](../research/survival_results.md).
