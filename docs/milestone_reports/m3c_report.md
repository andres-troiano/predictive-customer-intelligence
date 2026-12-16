# M3.C — Survival Model Evaluation & Interpretation

**Status:** Complete; ready for owner review before M4.  
**Depends on:** Frozen M3.A outcomes/KM and M3.B selected models & validation predictions.  
**Config:** `configs/m3c.json`  
**Entry point:** `scripts/run_m3c.py`  
**Aggregates:** `artifacts/m3c/`  
**No retraining; no held-out evaluation.**

## 1. Executive summary

Frozen M3.B predictions were integrity-checked and deeply evaluated on validation only.

- **Integrity:** Alignment, selected-model reproduction (5,000-customer sample), and M3.B metric reconciliation all pass at both landmarks.
- **Predictive accuracy:** Logistic Full retains clear MeanDailyBrier gains vs KM and vs Temporal; paired bootstrap 95% CIs exclude zero for all primary improvements.
- **Calibration:** Individual probabilities are **not well calibrated** at longer horizons. H150 ECE is large (Full ≈ 0.126 at L30; ≈ 0.085 at L60). Aggregate survival is underpredicted (Full H150 gaps ≈ −5.3 pp L30; ≈ −1.4 pp L60). Gaps emerge early and accumulate.
- **Discrimination / targeting:** Highest-risk 20% captures ~44% (L30 Full) and ~51% (L60 Full) of H150 churn events (lift ≈ 2.2–2.5). Useful for prioritization; **not** evidence that retention interventions work.
- **Saturation at S=1:** Near-one predictions are almost entirely customers with remaining entitlement beyond the residual horizon; observed survival among them is 1.0. Not a numerical failure.
- **Structured comparator:** Counts reconcile (L30 56,571; L60 48,208). Full remains best on MeanDailyBrier; H150 underprediction persists (slightly less severe than full population at L30 Full; similar at L60 Full).
- **Implication for M4:** Prefer Logistic Full survival inputs, but treat absolute probabilities as biased for longer horizons. Do not assume H150 survival transfers cleanly to H180 monetary targets without explicit limitation diagnostics.

Validation was already used for M3.B regularization selection; all metrics here remain development-validation performance.

## 2. Experimental design

| Landmark | Models | Selected C | Validation n | Residual grid |
|---|---|---:|---:|---|
| L30 | KM, Temporal, Full | — / 0.01 / 0.001 | 62,973 | 0–120 |
| L60 | KM, Temporal, Full | — / 1.0 / 1.0 | 55,224 | 0–90 |

Population: acquisition 2015-11-01–2015-12-31; observation cutoff 2016-07-01; complete H150 follow-up (M3.A contract). Training used only for integrity/descriptive context. Held-out excluded.

## 3. Artifact integrity

| Check | L30 | L60 |
|---|---|---|
| Unique customers / shape / grid completeness | pass | pass |
| Selected C matches persisted objects | pass | pass |
| Prediction reproduction max \|Δ\| (n=5,000) | within 1e-8 | within 1e-8 |
| M3.B MeanDailyBrier / H150 Brier / AUC reconcile | pass | pass |

Warm-start coefficient snapshots from M3.B are consistent with stored validation curves.

### Prediction saturation

| Landmark | Spec | min S(H150) | max | exact 1 share | ≥0.999 share | Among ≥0.999: share r>D | Observed S among ≥0.999 |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 | Temporal | 0.499 | 1.0 | ~0.002% | 4.7% | 100% | 1.0 |
| L30 | Full | ≈0 | 1.0 | ~0.002% | 0.02% | (long r) | 1.0 |
| L60 | Temporal | 0.620 | 1.0 | small | elevated | 100% among near-one | 1.0 |
| L60 | Full | ≈0 | 1.0 | small | small | long-r driven | 1.0 |

M3.B’s L60 Temporal p90 ≈ 1.0 reflects long observable entitlement through H150, not display rounding or pathological saturation. No prediction edits were made.

## 4. Calibration

Signed gap = mean predicted survival − observed survival (pp). Negative ⇒ underpredict survival / overpredict cumulative churn.

### Calibration-in-the-large (selected checkpoints)

**L30**

| Checkpoint | KM gap (pp) | Temporal | Full | Full ECE |
|---|---:|---:|---:|---:|
| Day 0 | −2.96 | +1.04 | +0.98 | 0.014 |
| H90 | −1.12 | −5.70 | −3.89 | 0.103 |
| H120 | −0.79 | −5.29 | −3.97 | 0.114 |
| H150 | −1.24 | −6.13 | −5.31 | 0.126 |

**L60**

| Checkpoint | KM gap (pp) | Temporal | Full | Full ECE |
|---|---:|---:|---:|---:|
| Day 0 | +0.08 | +0.76 | +0.63 | (small) |
| H90 | +0.79 | −2.85 | +0.15 | — |
| H120 | +1.00 | −4.62 | −0.71 | — |
| H150 | +0.45 | −6.31 | −1.36 | 0.085 |

Equal-frequency (~10) tie-preserving bins. H150 reliability shows large group-level errors (Full max \|gap\| ≈ 0.31 at L30; some L60 Full groups exceed 0.50). KM is a single calibration point per landmark/horizon.

L30 Full overpredicts churn counts at H150 (expected − observed ≈ +3.3k events). L60 Full is closer in aggregate but still miscalibrated within risk strata.

**Do not** treat ECE as a selection criterion; M3.B MeanDailyBrier selection is preserved. No recalibration was applied.

## 5. Risk stratification

H150 predicted risk \(R=1-S\). Fractional allocation within tied scores. KM reference: Capture@q = q, Lift@q = 1.

### L30 Full

| Target q | Capture | Lift |
|---:|---:|---:|
| 5% | 0.117 | 2.34 |
| 10% | 0.227 | 2.27 |
| **20%** | **0.444** | **2.22** |
| 30% | 0.606 | 2.02 |

### L60 Full

| Target q | Capture | Lift |
|---:|---:|---:|
| 5% | 0.145 | 2.90 |
| 10% | 0.281 | 2.81 |
| **20%** | **0.507** | **2.53** |
| 30% | 0.708 | 2.36 |

**Business reading:** targeting the highest-risk fifth of customers concentrates roughly half of observed H150 churn events at L60 Full (~44% at L30 Full). This is ranking utility only—not causal evidence that intervening on those customers would prevent churn or create positive incremental value.

Temporal alone also beats random targeting but is weaker than Full at L60.

## 6. Subgroup and temporal stability

Prespecified dimensions only. KM uses the frozen population curve within each subgroup (not refit).

Highlights:

- **Acquisition month:** Full MeanDailyBrier gains hold in Nov and Dec 2015. L30 Dec shows a more negative H150 Full gap (−7.2 pp) than Nov (−3.7 pp).
- **Plan duration:** Gains present for plan_30 (structured) and other known plans. Unknown/ambiguous cells are small (n≈120–130).
- **Auto-renew:** Disabled customers have higher churn and larger Full gains (L30 Full−KM MeanDailyBrier ≈ 0.050). Enabled customers still improve, with smaller absolute skill.
- **Entitlement timing:** `r=0` is a high-churn cell (L30 62%; L60 51%). Full gains are largest at L30 `r=0`. `r>D` has essentially no events (unstable for discrimination); near-one predictions concentrate here.
- **L60 `r=0` calibration anomaly:** Full signed H150 gap ≈ **+21.5 pp** (severe overprediction of survival among expire-on-landmark customers)—a localized calibration failure despite better aggregate L60 Full gap.
- Small/unstable cells flagged when n&lt;50 or events/nonevents&lt;10; avoid strong conclusions there.

## 7. Temporal error diagnostics

Daily mean predicted vs observed survival, gaps, Brier, and expected vs observed event mass (`P(T=d)=S(d−1)h(d)` summed over the full validation risk set).

- **L30 Full:** first negative gap at residual day 1; material (&lt; −1 pp) by day **14**; terminal ≈ −5.3 pp. Error accumulates rather than appearing only at a single spike.
- **L60 Full:** first negative day 1; material by day **53**; terminal ≈ −1.4 pp.
- Entitlement-centered relative-day mass (`d − r`) shows strong observed and predicted concentration near relative day 0; post-expiration risk remains imperfectly matched (hypothesis: time-constant covariates + residual-day dummies imperfectly capture post-expire dynamics and cohort mix). Billing-aligned spikes are visible in event-mass plots.

These are diagnostic hypotheses, not feature changes.

## 8. Statistical uncertainty

Paired customer-level bootstrap (1,000 replicates; seed 20251215). Improvement(A over B) = MeanDailyBrier(B) − MeanDailyBrier(A).

| Landmark | Contrast | Point | 95% CI |
|---|---|---:|---|
| L30 | Temporal over KM | 0.0178 | [0.0170, 0.0187] |
| L30 | Full over KM | 0.0276 | [0.0265, 0.0289] |
| L30 | Full over Temporal | 0.0099 | [0.0090, 0.0107] |
| L60 | Temporal over KM | 0.0021 | [0.0015, 0.0026] |
| L60 | Full over KM | 0.0102 | [0.0093, 0.0110] |
| L60 | Full over Temporal | 0.0081 | [0.0073, 0.0088] |

Customer-averaged MSE equals MeanDailyBrier under complete follow-up (verified). H150 calibration-gap bootstrap CIs for logistic models exclude zero (negative). Intervals are conditional on fitted models and these validation cohorts; they exclude training and hyperparameter-selection uncertainty and are not a held-out substitute.

## 9. Model interpretation

Logistic Full (regularized; associative only):

- **Entitlement:** large positive coefficient on `day_equals_entitlement_end`; negative on before/after and on scaled `remaining_entitlement_days`.
- **Customer features (examples):** higher hazard associations with `n_cancel_events_observed` and `days_since_last_payment`; lower with `observable_is_auto_renew` and (L60) `n_renewal_like_events_observed` / transaction recency contrasts.
- Coefficients are L2-shrunk, depend on scaling and reference levels, and are **not causal**.

## 10. Structured CLV readiness

| Landmark | Structured n | Reconciled vs expected | Full MeanDailyBrier | Full H150 AUC | Full H150 gap (pp) | vs full-pop gap (Δ pp) |
|---|---:|---|---:|---:|---:|---:|
| L30 | 56,571 | yes | 0.1386 | 0.752 | −4.83 | +0.48 (less negative) |
| L60 | 48,208 | yes | 0.1018 | 0.735 | −1.46 | −0.10 (similar) |

Aggregate underprediction persists inside the structured comparator. Temporal alone adds little MeanDailyBrier skill at L60 within structured customers; Full remains preferred.

**M4 implications:** Survival inputs can support a bounded renewal approximation, but (1) absolute H150 probabilities are biased; (2) horizon is H150 while monetary labels are H180—extrapolation is a specification risk; (3) improved Brier/AUC does not guarantee better monetary MSE; (4) calibration and `r=0` subgroup issues should be tracked as sensitivity diagnostics, not silently ignored.

## 11. Scientific conclusions

1. **Entitlement timing** contributes meaningful predictive value vs KM at L30 and modest value at L60 (bootstrap-confirmed).
2. **Customer observables** add further MeanDailyBrier skill at both landmarks (Full over Temporal CIs exclude zero).
3. Improvements are **robust to customer-level resampling** on this validation cohort, but not proven under temporal shift or held-out evaluation.
4. **Calibration is inadequate** for taking longer-horizon probabilities at face value, especially L30 and Temporal at L60.
5. **Risk ranking is useful** for concentrating churners in high-risk quantiles.
6. **Downstream value estimation** should use Full predictions cautiously: good ranking, biased levels, H150≠H180, structured-population gaps remain.

## 12. Recommendations and remaining decisions

For owner decision (not implemented here):

1. **Retain Logistic Full** as the primary M3 survival specification for M4 planning.
2. **Calibration limitations warrant a bounded investigation** (diagnostic only; recalibration optional later)—especially L30 H150 and L60 `r=0`.
3. No evidence that M3.B model definitions are invalid; the main threat to M4 is **miscalibrated absolute survival** and **horizon mismatch**, not ranking collapse.
4. **Survival modeling (M3) can close** after owner acceptance of these limitations, with M4 documenting how survival probabilities enter the structured comparator.

## 13. Reproduction and engineering summary

```bash
uv sync --extra dev
# Prerequisites: M1.A–C, M3.A, M3.B artifacts already present
uv run python scripts/run_m3c.py
uv run pytest -q
```

| Path | Role |
|---|---|
| `configs/m3c.json` | Paths, checkpoints, bootstrap, targeting fractions |
| `src/customer_intelligence/m3c/` | Integrity, calibration, risk, subgroups, temporal, bootstrap, interpret, figures, pipeline |
| `scripts/run_m3c.py` | Entry point |
| `tests/test_m3c_evaluation.py` | Focused evaluation tests |
| `docs/milestone_reports/m3c_report.md` | This report |
| `README.md` | Status / reproduction |

Runtime ≈ **27 s**. Tests: **125 passed** (2 pre-existing ConvergenceWarning notes in M3.B synthetic fit test).

Artifacts: `artifacts/m3c/*.json`, figures under `artifacts/m3c/figures/`. Customer-level M3.B predictions unchanged.

Unresolved for review: severe local miscalibration in some reliability strata and L60 `r=0`; boundary-selected M3.B \(C\) values remain as previously flagged.
