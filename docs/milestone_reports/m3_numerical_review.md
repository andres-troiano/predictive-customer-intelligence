# M3 — Targeted numerical convergence and feature-integrity review

**Status:** Complete; for owner review before close-M3 / M3.D / M4 decisions.  
**Scope:** Frozen M3.B selected models only. No overwrite of M3.B artifacts. No held-out use. No recalibration. No hyperparameter search.  
**Aggregates:** `artifacts/m3_numerical_review/`  
**Local reference fits / predictions:** `data/interim/m3_numerical_review/` (unpublished)  
**Code:** `src/customer_intelligence/m3_numerical_review/`, `scripts/run_m3_numerical_review.py`  
**Tests:** `tests/test_m3_numerical_review.py` (plus full suite: 129 passed)

## Reproduction

```bash
uv sync --extra dev
uv run python scripts/run_m3_numerical_review.py
uv run pytest -q
```

Requires existing M3.A customers and M3.B `data/interim/m3b/model_*.joblib` + validation arrays.

---

## 1. Motivation (verified)

Training customers all have known `r` (L30: 50,210; L60: 43,008). Person-period designs inherit `r_known ≡ 1`.

Persisted Logistic Full entitlement coefficients satisfy, to numerical precision:

`coef(before) + coef(equals) + coef(after) = coef(r_known)`

and the design identity:

`before + equals + after = r_known` on every training row.

With an **unpenalized intercept** and **L2-penalized features**, a nonzero coefficient on an all-ones column is not a minimum-penalty representation of the same logits.

**Report correction:** The M3.C diagnostic supplement listed L30 Full intercept ≈ −4.362. The persisted object intercept is **−1.858**. Entitlement coefficients in the supplement match the persisted model. Likely cause: informal absorption of `r_known` into the intercept when summarizing (−1.858 + −2.050 ≈ −3.91; further indicator-centering ≈ −4.6). Historical M3.C files were not modified.

---

## 2. Training design audit

All four selected models: sklearn `LogisticRegression`, solver **saga**, `fit_intercept=True`, L2 via `C`, `tol=0.001`, `max_iter=1000`, `warm_start=True`. Persisted objects are **coefficient snapshots** cloned after each `C` (M3.B); `n_iter_` is absent on disk. sklearn 1.9.1.

| Model | Train rows × features | Format | Events | Selected C | Intercept |
|---|---:|---|---:|---:|---:|
| L30 Temporal | 4,805,517 × 125 | CSR float64 | 14,363 | 0.01 | −5.545 |
| L30 Full | 4,805,517 × 167 | CSR float64 | 14,363 | 0.001 | −1.858 |
| L60 Temporal | 3,490,669 × 95 | CSR float64 | 7,202 | 1.0 | −4.972 |
| L60 Full | 3,490,669 × 138 | CSR float64 | 7,202 | 1.0 | −3.985 |

### Entitlement columns (all models)

| Column | Train behavior |
|---|---|
| `r_known` | **Exactly 1 on every row** (constant; all-ones) |
| `before + equals + after` | **Equals `r_known` on every row** (max abs residual 0) |
| `remaining_entitlement_days` | Scaled numeric (train mean/std); not constant |
| `residual_day__*` | One-hot; day 0 reference dropped |

Additional all-zero **missingness indicators** appear in Full specs (no missing numerics after train impute policy)—constant zeros, coefficients 0.

Feature-name ↔ coefficient-index alignment with persisted `feature_names`: **OK**.

No discrepancy with prior reports on `r` knownness; the constant-column implication was previously under-emphasized.

---

## 3. Exact optimization objective

sklearn 1.9.1 `LinearModelLoss` uses the **sample-averaged** objective:

\[
J_{\mathrm{avg}}(w,b)=\frac1n\sum_i \mathrm{BCE}(y_i,\sigma(x_i^\top w+b))+\frac{\|w\|_2^2}{2Cn}
\]

with `l2_reg_strength = 1/(C n)` and **no penalty on the intercept**.

Equivalent **summed** objective used for diagnostics:

\[
J_{\mathrm{sum}}=\sum_i\mathrm{BCE}+\frac{\|w\|_2^2}{2C},\quad
g_b=\sum_i(p_i-y_i),\quad
g_w=X^\top(p-y)+w/C.
\]

Computed on the **full** person-period training matrix (batched; no subsample).

### Gradient / objective diagnostics (original SAGA snapshots)

| Model | ∑NLL | L2 (sum) | J_sum | g_b | ‖g_w‖_∞ | ‖g_w‖_2 | Dominant g_w feature |
|---|---:|---:|---:|---:|---:|---:|---|
| L30 Temporal | 61,288 | 2,136 | 63,424 | 44.1 | 0.100 | 0.153 | `r_known` |
| **L30 Full** | **61,963** | **8,947** | **70,910** | **2,040** | **10.57** | **13.14** | **`r_known`** |
| L60 Temporal | 35,383 | 117.7 | 35,501 | 1.86 | 0.30 | — | residual days / entitlement |
| **L60 Full** | **33,032** | **34.0** | **33,066** | **6.63** | **6.34** | **35.5** | residual-day dummies |

**Finding:** L30 Full is **not** at a numerically accurate stationary point (intercept gradient ~2×10³ on the summed scale; largest feature gradient on the redundant `r_known` column). L60 Full also shows nontrivial feature gradients (especially residual-day columns) under weak regularization `C=1`. Temporal specs are closer to stationarity.

---

## 4. Constant-column reparameterization

Transformation on an independent copy:  
`b ← b + coef(r_known)`, `coef(r_known) ← 0`.

| Model | max ‖Δlogit‖ | max ‖Δp‖ | Δ∑NLL | ΔL2 | ΔJ_sum |
|---|---:|---:|---:|---:|---:|
| L30 Temporal | ~1e-14 | ~1e-16 | 0 | −9.78 | −9.78 |
| L30 Full | ~1e-14 | ~1e-16 | ~0 | **−2,102** | **−2,102** |
| L60 Temporal | ~1e-14 | ~1e-16 | 0 | −2.04 | −2.04 |
| L60 Full | ~1e-14 | ~1e-16 | 0 | −1.84 | −1.84 |

**Interpretation**

- Logits/probabilities **unchanged** → pure penalty waste from non-identifiability under L2 + unpenalized intercept.
- Does **not** by itself change predictions.
- Centering the three entitlement indicators into the intercept yields further L2 reduction at unchanged logits (e.g. L30 Full additional ~−700 on L2 beyond absorbing `r_known`).

---

## 5. Independent L-BFGS reference fits

Same train rows, outcomes, preprocessing, design, `C`, unpenalized intercept.  
Method: `scipy.optimize.minimize` L-BFGS-B with analytical summed objective/gradient; init = reparameterized M3.B coefficients; `maxiter=150`, `gtol=1e-8`.  
Stored under `data/interim/m3_numerical_review/reference_L*.joblib` — **does not replace M3.B**.

| Model | Success | nit | Runtime (s) | ΔJ_sum vs SAGA | ref `r_known` | ref ‖g_w‖_∞ | ref g_b |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 Full | yes | 44 | 22 | **−3,711** | ≈0 | 0.021 | 0.001 |
| L60 Full | no (iter limit) | 150 | 51 | −74 | −0.467 | 2.72 | 1.75 |
| L30 Temporal | yes | — | — | −14.1 | ≈0 | small | small |
| L60 Temporal | no (iter limit) | — | — | −3.1 | −0.042 | — | — |

L30 Full reaches a clearly better, nearly stationary point. L60 Full improves but remains incompletely converged at 150 iterations.

---

## 6. Original vs reference predictions

### Training hazards

| Model | max \|Δh\| | mean \|Δh\| | p99 \|Δh\| |
|---|---:|---:|---:|
| L30 Full | 0.139 | 0.00045 | 0.0037 |
| L60 Full | 0.241 | 0.00017 | 0.0013 |
| L30 Temporal | small | — | — |
| L60 Temporal | small | — | — |

### Validation (frozen population)

| Model | max \|ΔS_H150\| | MeanDailyBrier orig → ref | H150 Brier | H150 AUC | H150 gap (pp) | H150 ECE |
|---|---:|---|---|---|---|---|
| L30 Full | **0.324** | 0.12823 → **0.12770** (−0.00052) | 0.1594 → 0.1575 | 0.775 → 0.781 | **−5.31 → −2.71** | 0.126 → 0.115 |
| L60 Full | 0.245 | 0.09206 → 0.09203 (−3e-5) | 0.1242 → 0.1239 | 0.771 → 0.787 | −1.36 → −0.75 | 0.085 → 0.095 |
| L30 Temporal | 0.0065 | ~unchanged (−2e-4) | ~unchanged | ~unchanged | −6.13 → −6.03 | — |
| L60 Temporal | 0.0029 | ~unchanged | ~unchanged | ~unchanged | ~unchanged | — |

**Structured comparator H150 gap (Full):** L30 −4.83 → −2.88 pp; L60 −1.46 → −0.77 pp.

**L60 `r=0` H150 gap (Full):** **+21.52 → +22.40 pp** (not fixed; slightly worse). Temporal L60 `r=0` also essentially unchanged (~+19.6 pp).

**Finding:** Better optimization **does** move some individual survival predictions (up to ~0.3 on H150 for L30 Full) and modestly improves aggregate Brier/gap/ECE for L30 Full, but:

- MeanDailyBrier ranking conclusions (Full ≻ Temporal ≻ KM) are unchanged.
- Severe local calibration structure (tied prediction atoms; L60 `r=0`) is **not** resolved by numerical refinement alone.

---

## 7. Prediction-tie diagnostic (Logistic Full)

Using M3.C equal-frequency group indices and frozen H150 predictions.

### L30 Full

| Group | n | Pred range | # distinct S | # distinct raw allowlist vectors | Dominant pattern |
|---|---:|---|---:|---:|---|
| 4 | 6,316 | **exact single value** 0.686048… | **1** | **1** | All identical: `r=1`, plan 30, price 99, AR=1, 1 payment/txn, days_since_*=30, cancel=0, renewal-like=0, reg_to_acq=0. Obs S=0.918 |
| 5 | 5,956 | 0.686–0.730 | 374 | 374 | Mixed short-`r` (0/1/2/3/30…); not a single atom. Obs S=0.400 |
| 7 | 11,459 | **exact** 0.861663… | **1** | **1** | All identical: `r=31`, plan 30, price 99, AR=1, 2 payments, renewal-like=1, days_since_*=0. Obs S=0.997 |

### L60 Full

| Group | n | Pred range | # distinct S | # distinct raw vectors | Dominant pattern |
|---|---:|---|---:|---:|---|
| 3 | 1,278 | 0.870–0.879 | 139 | 139 | Mostly `r∈{0,1,2}`, plan 30, AR=1; heterogeneous outcomes (obs S=0.300) |
| 4 | 5,820 | **exact** 0.878542… | **1** | **1** | All `r=2`, plan 30, AR=1, 2 pays, renewal-like=1, days_since_*=29. Obs S=0.996 |
| 6 | 11,444 | **exact** 0.880493… | **1** | **1** | All `r=1`, plan 30, AR=1, 2 pays, renewal-like=1, days_since_*=30. Obs S=0.998 |

**Cause of exact ties:** Identical observable allowlisted customer-feature vectors ⇒ identical Full linear predictors (deterministic). Not storage rounding (single IEEE value; range 0). Preprocessing does not create the ties beyond encoding those identical inputs.

**Train support:** Exact validation atoms often have **n_train=0** (specific day-count / payment combinations), while nearby plan-30 / AR-on mass is abundant in train. This is consistent with **temporal composition shift** of common commercial trajectories, not a software bug.

---

## 8. Answers to the scientific questions

1. **Are constant-column coefficients consistent with the design and exact objective?**  
   **No** as a minimum-penalty representation. They are consistent with a **redundant** design (`r_known≡1`, indicators partition) under incomplete SAGA optimization. Absorbing `r_known` into the intercept leaves training logits unchanged and strictly reduces L2.

2. **Did original SAGA fits reach sufficiently accurate solutions?**  
   **L30 Full: no** (large summed gradients). **L60 Full: imperfect** (nonzero residual-day gradients; L-BFGS still improving at iter 150). Temporal fits are closer.

3. **Did an independent optimizer change predicted survival materially?**  
   **Somewhat for individuals** (L30 Full max \|ΔS_H150\|≈0.32), **small for aggregates** (MeanDailyBrier Δ≈−5e-4). L60 Full aggregate changes tiny; some individual hazards move.

4. **Did this affect main M3.B/M3.C conclusions?**  
   **Ranking / skill conclusions: no material change.**  
   **Calibration levels: partially**—L30 Full aggregate H150 gap improves (−5.3→−2.7 pp), ECE improves slightly; **L60 `r=0` and large opposite-signed tied bins remain**. Max group gap barely changes at L30.

5. **Are large tied prediction blocks legitimate feature atoms?**  
   **Yes.** Exact ties = identical allowlist feature vectors (often a single commercial pattern). Group 5 / L60 Group 3 are near-ties with many distinct vectors and heterogeneous outcomes.

6. **Relation of severe local calibration errors to optimization / representation / shift / specification?**  
   - **Optimization:** contributes to global level error (esp. L30 Full) but is **not** the primary explanation of opposite-signed adjacent bins or L60 `r=0`.  
   - **Feature representation:** discrete entitlement/plan atoms force identical predictions for many customers; bins mix atoms with very different outcomes.  
   - **Temporal shift:** exact validation atoms often absent from train.  
   - **Specification limits:** time-constant covariates + residual-day dummies remain limited for mid-horizon dynamics after expire-on-landmark.

7. **Is a corrected full M3.B rerun required?**  
   **Not strictly required to preserve scientific ranking conclusions.** A **bounded refit** of selected Full models with (a) drop or constrain `r_known` when universally one, (b) stricter convergence / L-BFGS or equivalent, would improve numerical hygiene and modestly improve L30 calibration aggregates. Re-running the entire `C` grid is optional; candidates were compared under similar SAGA accuracy, so relative selection is likely stable, but absolute objectives were not fully optimized (especially L30 Full at `C=0.001`).

8. **Recalibration vs specification investigation vs M4?**  
   Recommendation for owner:

   - **Do not** treat numerical cleanup alone as sufficient to “fix” calibration.  
   - **Optional bounded hygiene pass** (drop constant `r_known`; stricter optimizer) before any M3.D.  
   - If M4 needs **calibrated absolute probabilities**, proceed to a **bounded M3.D** focused on probability-level correction and/or entitlement-atom behavior—not a new model family search.  
   - If M4 will use Full mainly as a **ranking / relative-risk** input with explicit level bias diagnostics, M3 can close with the documented limitations.  
   - **Do not** proceed to M4 assuming H150 probabilities are locally reliable for expire-on-landmark or mid-prediction tied strata.

---

## 9. Engineering summary

| Item | Detail |
|---|---|
| Files added | `src/customer_intelligence/m3_numerical_review/*`, `scripts/run_m3_numerical_review.py`, `tests/test_m3_numerical_review.py`, this report |
| Aggregate artifacts | `artifacts/m3_numerical_review/*.json` |
| Local reference outputs | `data/interim/m3_numerical_review/` |
| Runtime | ~3 minutes for design/objective/L-BFGS/scoring path (L-BFGS ~22–51 s per Full model) |
| Memory | Sparse CSR; batched matvecs; peak dominated by ~5M×167 CSR + validation scoring |
| M3.B artifacts | Unchanged |
| Held-out | Not inspected |

---

## 10. Bottom line for owner review

The reported nonzero `r_known` coefficients are a **real numerical / representation issue** under L2 + intercept, confirmed by design identities, gradients, and reparameterization. Independent optimization improves the training objective and modestly improves L30 Full aggregate calibration, but **does not remove** the severe local calibration failures tied to identical customer-feature atoms and L60 `r=0` dynamics. Those point to **feature discreteness + temporal shift + hazard specification limits**, not merely an unfinished SAGA run.
