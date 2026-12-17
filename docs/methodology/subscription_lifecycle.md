# Subscription Lifecycle Reconstruction and Churn Definition

Predicting retention from subscription records requires a precise account of when service entitlement begins and ends, when a first churn is confirmed, and what information is knowable on any given day. This chapter separates **transactions**, **payments**, **service entitlement**, **subscription episodes**, and **churn**, and defines how those concepts are reconstructed from KKBox transaction records—including effective churn, grace-period confirmation, reactivation, and point-in-time observability. It underpins the [evaluation protocol](evaluation_protocol.md), [survival models](survival_modeling.md), and [customer value models](customer_value_modeling.md). Population and payment definitions appear in [Data Sources and Analytical Population](data_and_population.md).

## 1. Concepts kept distinct

| Concept | Meaning |
|---|---|
| Transaction | A recorded subscription event (payment, cancel, or other update) |
| Recorded eligible payment | Positive non-cancel amount under the payment rules |
| Entitlement | Calendar coverage implied by membership expiration fields after valid updates |
| Episode | Continuous subscription tenure under the grace-period renewal rule |
| Effective churn | Expiration date of an episode that is not renewed within grace |
| Confirmation | Effective churn plus the 30-day grace period |
| Reactivation | A new entitlement-valid event after confirmation, starting a later episode |

A cancellation flag is **not** automatically a churn event. Zero-payment non-cancel rows may still update entitlement. Reactivation after confirmation does **not** erase the original first-churn event of the acquisition episode.

Episode continuity under the grace-period rule is distinct from uninterrupted service entitlement. After the current expiration date and before a within-grace renewal, the customer may already lack active entitlement while the episode remains open for renewal ascertainment. A qualifying renewal within grace continues the episode and prevents that expiration from becoming an effective churn event; it does not rewrite the historical entitlement gap between expiration and renewal.

## 2. Transaction chronology

### 2.1 Calendar conventions

Dates are inclusive calendar dates. Observable customer state at a cutoff $T$ is an **end-of-day** state after applying all events with `transaction_date ≤ T` under a deterministic same-day order.

### 2.2 Same-day ordering

True intraday chronology is unavailable. When multiple events share a calendar day, the project applies a deterministic policy:

1. Process **cancellations before** non-cancel updates (`cancel_before_renew`).
2. Then order by expiration ascending, longer plan / larger amount, and provenance keys.

This policy is **not** claimed to recover wall-clock order. An alternative `renew_before_cancel` sensitivity is computed for diagnostics: among customers with multi-event days, a bounded minority of episode signatures change. Survival and monetary pipelines treat same-day sensitivity as a quality stratum rather than inventing timestamps.

A deterministic order is necessary so that entitlement, landmark states, and labels are reproducible and prefix-invariant under as-of replay.

## 3. Entitlement reconstruction

### 3.1 Valid entitlement updates

An event may update entitlement only when the expiration date is parseable, the expiration date is on or after `transaction_date`, and the expiration date lies in the configured validity window **2015-01-01 – 2030-12-31** (inclusive). The source field is `membership_expire_date`. Events with invalid expiration dates are flagged and do not fabricate coverage intervals.

### 3.2 Update rules

Let `current_expire` be the entitlement endpoint after prior valid events in the episode.

- **Non-cancel valid event:**  
  `current_expire ← max(current_expire, event.membership_expire_date)` (extension / renewal-like update).
- **Cancel valid event:**  
  `current_expire ← event.membership_expire_date` (may **shorten** previously claimed coverage).

Zero-payment non-cancel events may extend entitlement. Eligible payments for monetary sums remain defined by the payment rules; entitlement updates are a separate concept.

### 3.3 Later cancellations and landmark information

Because cancel updates can shorten expiration, a future cancel after landmark $T$ can change the *retrospective* full-history expiration date while leaving the **observable** expiration date at $T$ unchanged. Predictors use only the prefix `transaction_date ≤ T`. Survival models therefore do **not** impose a deterministic zero hazard before the currently observable remaining entitlement: future shortening is possible and must not be assumed away at prediction time ([survival modeling](survival_modeling.md)).

### 3.4 Episodes

An episode begins at the first entitlement-valid event of that tenure. It continues while renewals (entitlement-valid non-gap updates) arrive on or before the current expiration date $+ 30$ days (inclusive grace). When no such renewal arrives, the episode ends with effective churn at the last expiration date. The expiration date itself is not an effective churn event if a qualifying renewal arrives within grace.

## 4. Acquisition episode and reactivation

For the registration-aligned paid-acquisition population, analysis is anchored to the **acquisition episode**: the episode associated with acquisition date $A$ (first recorded eligible payment).

- Pre-acquisition entitlement may exist and is flagged; it does not redefine acquisition.
- **First-episode churn** is the first effective churn of the acquisition episode.
- A later entitlement-valid event after confirmation starts a **subsequent episode** (reactivation). Reactivation need not be a positive payment.
- Landmark “reactivated” means the customer is already in a later episode at the landmark. Such customers are excluded from the first-episode survival risk set but retained in full-population monetary evaluation.

Primary survival targets therefore concern first acquisition-episode churn, not recurrent-event modeling of all future churns.

## 5. Effective churn and confirmation

### 5.1 Notation

| Symbol | Definition |
|---|---|
| $E$ | Effective churn date (last expiration date of the episode when not renewed within grace) |
| $G$ | Grace period length in days ($G = 30$) |
| $C_{\mathrm{obs}}$ | Observation cutoff (administrative end, or a historical fit/selection date) |
| Confirmation date | $E + G$ |

Inclusive grace: a renewal on day $E + 30$ continues the episode.

### 5.2 Single-grace ascertainment

A confirmed effective churn is ascertainable at cutoff $C_{\mathrm{obs}}$ when:

$$
\text{confirmation\_date} \le C_{\mathrm{obs}}
\qquad\text{equivalently}\qquad
E \le C_{\mathrm{obs}} - G.
$$

**Do not** require $\text{confirmation\_date} \le C_{\mathrm{obs}} - G$. That rule applies the grace delay twice and truncates the observable event window.

The same single-grace rule is used at initial fit, validation/selection, final refit, and held-out evaluation, substituting the relevant observation cutoff for $C_{\mathrm{obs}}$.

### 5.3 Incomplete grace and unresolved outcomes

- Unconfirmed residual effective churns are not labeled as confirmed events.
- Incomplete grace at the observation end is not treated as known event-free survival through confirmation.
- Unresolved invalid-expiration histories are excluded or conservatively handled with quality flags rather than imputed as event-free.

## 6. Observable customer states

At landmark date $T = A + L$, prefix replay assigns an acquisition-anchored observable state, including:

| State | Interpretation (acquisition-anchored) |
|---|---|
| Active | Observable first-acquisition-episode entitlement covering $T$, with expiration on or after $T$ under the inclusive-active rule used for survival |
| In grace | Past the expiration date but within grace, not yet confirmed |
| Confirmed churned | Confirmation date on or before $T$ |
| Reactivated | Later episode already begun by $T$ |
| Unresolved | Quality / invalid-expiration unresolved histories |
| Beyond observation end | Landmark or follow-up not fully inside observation |

Survival modeling uses the **inclusive-active** first-episode risk set (active entitlement with expiration date $\ge T$, reliable acquisition anchor). Monetary evaluation retains members of the registration-aligned paid-acquisition population regardless of landmark state, including churned and reactivated customers.

## 7. Point-in-time reconstruction

### 7.1 Prefix replay

Observable state and predictors at $T$ use only events with:

$$
\texttt{transaction\_date} \le T.
$$

Subsequent transactions may define evaluation labels (churn confirmation, remaining payments) but must not enter predictors.

### 7.2 Historical fitting cutoffs

When simulating knowledge at a historical fit or selection date $C_{\mathrm{obs}}$, survival labels use the same ascertainment rule with that $C_{\mathrm{obs}}$. Administrative-end labels are not blindly reused for historical as-of training.

### 7.3 Leakage prevention

Forbidden as predictors: customer identifiers as features, undated demographics, retrospective full-history quality flags that encode future ordering sensitivity, and any quantity requiring post-$T$ transactions.

## 8. Worked examples (synthetic)

Examples below are synthetic and use the reconstruction rules above. They are not real customers. Assume sufficient observation follow-up and no intervening events unless noted.

### Example A — Renewal on or before expiration

- Current entitlement expires on calendar day $D$.
- A non-cancel entitlement-valid renewal with `transaction_date` $\le D$ extends `current_expire` via $\max(\texttt{current\_expire},\ \texttt{event.membership\_expire\_date})$.
- The episode continues; that expiration does not become an effective churn event.
- Continuous entitlement is preserved through the renewal (no post-expiration gap).

### Example B — Inclusive grace-period boundary

Suppose the current expiration date is **2015-03-01**. Under $G = 30$, the inclusive grace deadline is **2015-03-31**. Consider a subsequent entitlement-valid non-cancel renewal on each of the following dates (no other intervening events; observation follow-up sufficient to ascertain confirmation if needed):

| Renewal transaction date | Episode continuity | Effective churn? | Notes |
|---|---|---|---|
| 2015-03-01 | Continues | No | Renewal on the expiration date; entitlement extends without a post-expiration gap |
| 2015-03-15 | Continues | No | Within grace; episode continues. Entitlement may have lapsed after 2015-03-01 until the renewal |
| 2015-03-31 | Continues | No | Inclusive grace boundary (`transaction_date` $\le$ expiration date $+ 30$); still not an effective churn |
| 2015-04-01 | Prior episode ends; new episode begins | Yes for prior episode | `transaction_date` exceeds the grace deadline; $E =$ 2015-03-01, confirmation $=$ 2015-03-31; the 2015-04-01 event is a reactivation start |
| No subsequent renewal | Prior episode ends | Yes | $E =$ 2015-03-01, confirmation $=$ 2015-03-31 |

The expiration date **2015-03-01** becomes an effective churn date only when no qualifying renewal arrives on or before **2015-03-31**. A renewal within grace continues the episode; it does not convert that expiration date into a churn event.

### Example C — Effective churn and confirmation under cutoffs

- Last expiration date $E = 2015\text{-}03\text{-}01$; no entitlement-valid renewal with transaction date $\le E + 30$.
- Effective churn $E = 2015\text{-}03\text{-}01$; confirmation $= 2015\text{-}03\text{-}31$.
- At observation cutoff $C_{\mathrm{obs}} = 2015\text{-}04\text{-}15$, the event is ascertainable because confirmation $\le C_{\mathrm{obs}}$.
- At $C_{\mathrm{obs}} = 2015\text{-}03\text{-}20$, confirmation is not yet available; the history must not be treated as confirmed event-free through confirmation.

### Example D — Reactivation after confirmation

- Acquisition episode confirms churn at $E + 30$.
- Later entitlement-valid event on day $E + 45$ starts episode 2.
- First-churn time of the acquisition episode remains $E$.
- At a landmark after reactivation, survival risk-set membership for *first* acquisition-episode churn is false; monetary evaluation may still include the customer.

### Example E — Expiration exactly on the landmark (duration zero)

- Landmark $T = A + 30$.
- Observable acquisition-episode expiration date equals $T$ (inclusive-active: eligible).
- If effective churn is also on $T$ and later confirmed under cutoff $C_{\mathrm{obs}}$, residual calendar duration is

$$
(E - T).\mathrm{days} = 0.
$$

- Duration-zero events are valid and must be retained in discrete-time modeling (day index 0).

## 9. Limitations

- Date-level resolution and deterministic same-day ties leave residual ambiguity (~1% of the analytical population is ordering-sensitive under the alternative policy).
- Finite follow-up produces incomplete-grace and administrative censoring classes.
- Unobserved offline behavior and pre-window subscriptions are invisible.
- Reconstruction relies on recorded subscription transactions and documented competition semantics; it is not a full production billing system audit.

These limitations motivate transparent risk-set definitions, as-of labeling, and cautious interpretation of absolute probabilities in later modeling chapters.
