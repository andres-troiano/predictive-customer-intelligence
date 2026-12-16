# M3 corrected — Numerically reliable reproduction of the M3.B/C survival experiment

**Status:** Complete; stop for owner review. Do not proceed to M4 automatically.  
**Scope:** Bounded methodological correction only. Same population, landmarks, predictors, C-grid, MeanDailyBrier selection, and M3.C evaluation definitions. No recalibration, new features, model-family search, held-out use, or final refit.  
**Config:** `configs/m3_corrected.json`  
**Entry point:** `scripts/run_m3_corrected.py`  
**Code:** `src/customer_intelligence/m3_corrected/`  
**Aggregates / figures:** `artifacts/m3_corrected/`  
**Corrected models & predictions (local, unpublished):** `data/interim/m3_corrected/`  
**Historical artifacts preserved:** `artifacts/m3b/`, `artifacts/m3c/`, `artifacts/m3_numerical_review/`, `data/interim/m3b/` (unchanged)

Runtime of the completed corrected run: **≈1,181 s (~20 min)**.

---

## 1. Executive summary

All **16** original logistic candidates were re-optimized with deterministic L-BFGS-B on the exact original Bernoulli + L2 objective (float64, unpenalized intercept). **All 16 were numerically accepted** under predeclared scale-aware criteria.

| Landmark | Spec | Selected C (original) | Selected C (corrected) | Corrected MeanDailyBrier | vs KM skill |
|---|---|---:|---:|---:|---:|
| L30 | Temporal | 0.01 | **0.01** | 0.13788 | 0.115 |
| L30 | Full | 0.001 | **0.001** | 0.12770 | 0.181 |
| L60 | Temporal | 1.0 | **1.0** | 0.10015 | 0.020 |
| L60 | Full | 1.0 | **1.0** | 0.09199 | 0.100 |

**Answers to the milestone questions**

1. **Selected C values after accurate optimization:** unchanged vs original M3.B at every landmark/spec (L30 Temporal 0.01; L30 Full 0.001; L60 Temporal/Full 1.0). Boundary selections remain for L30 Full and both L60 specs.
2. **Predictive ranking:** unchanged. Logistic Full ≻ Temporal ≻ KM on MeanDailyBrier at both landmarks. Paired bootstrap 95% CIs for Full−Temporal and Full−KM exclude zero.
3. **Calibration after numerical correction:** aggregate H150 Full survival gap improves materially at L30 (−5.31 → **−2.71 pp**) and modestly at L60 (−1.36 → **−0.73 pp**). H150 ECE remains large (Full ≈ **0.115** L30; ≈ **0.097** L60). Local opposite-signed tied-pattern errors and L60 `r=0` overprediction (**~+22 pp**) remain.
4. **Suitability for closing M3 / starting M4:** Corrected artifacts are the preferred technical basis for subsequent modeling **subject to owner review**. Numerical integrity is restored; remaining issues are statistical/model-form limitations, not optimizer failure. Absolute probabilities still need cautious use for longer-horizon CLV inputs.

Validation remains development-validation performance (already used for C selection). This is **not** held-out performance.

---

## 2. Original optimization issue

The M3 numerical review established that sklearn SAGA fits (especially L30 Logistic Full) were not at accurate stationary points of the intended objective:

- Training designs have `r_known ≡ 1` and `before + equals + after = r_known`.
- With an **unpenalized intercept** and **L2-penalized features**, a nonzero `r_known` coefficient wastes penalty and marks a non-minimum-penalty representation.
- L30 Full SAGA snapshot: \(J_{\mathrm{sum}} \approx 70{,}910\), intercept gradient \(\approx 2{,}040\), \(\|g_w\|_\infty \approx 10.6\) (dominated by `r_known`).
- Independent L-BFGS reference fits lowered training objectives (L30 Full to ≈67,199) and modestly improved aggregate calibration, but L60 references stopped at a 150-iteration cap and were **not** fully converged references.

This milestone reproduces the **full 16-candidate grid** with an adequate L-BFGS budget rather than patching selected models only.

---

## 3. Scientific contracts preserved

| Contract | Preserved |
|---|---|
| Train: acq 2015-01–04, cutoff 2015-11-01 | Yes |
| Validation: acq 2015-11–12, cutoff 2016-07-01 | Yes |
| Landmarks L30 / L60; H150; residual grids 0–120 / 0–90 | Yes |
| Inclusive-active eligibility; valid residual day-zero; single-grace; complete-status eval | Yes |
| Original M3.A person-period rows & static/temporal allowlists | Yes |
| Decision B (no deterministic zero-hazard before expiration) | Yes |
| C ∈ {0.001, 0.01, 0.1, 1.0}; Temporal & Full only | Yes |
| Selection = lowest validation MeanDailyBrier; ties → stronger regularization | Yes |
| Held-out untouched; no final refit; no monetary CLV | Yes |

---

## 4. Corrected objective, parameterization, and optimizer

### Objective (identical to original / numerical-review convention)

\[
J(w,b)=\sum_i\bigl[\mathrm{logaddexp}(0,z_i)-y_i z_i\bigr]+\frac{\|w\|_2^2}{2C},\quad z_i=x_i^\top w+b
\]

\[
g_b=\sum_i(\sigma(z_i)-y_i),\qquad g_w=X^\top(\sigma(z)-y)+w/C
\]

Intercept unpenalized. No class weights, oversampling, or alternative losses.

### Reduced parameterization (verified equivalent at the L2 optimum)

- Drop all-ones `r_known` (coefficient mapped back as **0**).
- Drop all-zero missingness columns (coefficients mapped as **0**).
- Retain the three entitlement indicators with the unpenalized intercept (original dummy geometry / penalty geometry unchanged).
- Mapping documented in `artifacts/m3_corrected/parameterization_L*.json`.

Acceptance criteria were written to `artifacts/m3_corrected/acceptance_criteria.json` **before** validation inspection of candidates:

- Finite objective/gradients
- \(|g_b|/\mathrm{events} \le 0.001\)
- \(\|g_w\|_\infty \le 0.05\) (reduced space)
- \(|\mathrm{coef}(r\_known)| \le 10^{-4}\) after expand
- Corrected \(J\) not materially worse than prior feasible SAGA/reference objectives when available

Optimizer: **L-BFGS-B**, `maxiter=2000`, `gtol=1e-7`, `ftol=1e-14`, float64 CSR batches, warm-start across ascending C (initialization from prior corrected fit only; never from validation outcomes).

Authoritative intercepts (from persisted corrected objects; do not use informal `r_known` absorption from older notes):

| Model | Intercept | C | `r_known` coef |
|---|---:|---:|---:|
| L30 Temporal | −6.184 | 0.01 | 0 |
| L30 Full | −5.536 | 0.001 | 0 |
| L60 Temporal | −8.756 | 1.0 | 0 |
| L60 Full | −7.646 | 1.0 | 0 |

Full coefficient tables: `artifacts/m3_corrected/coefficients_L*.json` (generated from persisted objects).

---

## 5. Numerical convergence diagnostics (all 16)

All candidates: optimizer success flag true; message `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`; **accepted=true**.

| Landmark / Spec | C | nit | nfev | \(J_{\mathrm{sum}}\) | MeanDailyBrier | \(|g_b|/\mathrm{events}\) | \(\|g_w\|_\infty\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| L30 Temporal | 0.001 | 20 | 21 | 72746.2 | 0.14342 | 5.0e-9 | 4.2e-4 |
| L30 Temporal | **0.01** | 51 | 55 | 63409.6 | **0.13788** | 1.8e-7 | 1.6e-3 |
| L30 Temporal | 0.1 | 147 | 165 | 60635.3 | 0.13882 | 1.1e-7 | 1.5e-3 |
| L30 Temporal | 1.0 | 284 | 319 | 60093.6 | 0.13972 | 1.5e-7 | 1.4e-3 |
| L30 Full | **0.001** | 37 | 43 | 67199.0 | **0.12770** | 3.8e-7 | 4.0e-3 |
| L30 Full | 0.01 | 136 | 151 | 59878.1 | 0.13027 | 4.3e-8 | 2.1e-3 |
| L30 Full | 0.1 | 375 | 414 | 57720.9 | 0.13177 | 3.6e-7 | 3.4e-3 |
| L30 Full | 1.0 | 918 | 1012 | 57221.3 | 0.13144 | 4.8e-7 | 7.5e-3 |
| L60 Temporal | 0.001 | 19 | 20 | 43188.2 | 0.10079 | 2.1e-8 | 3.2e-4 |
| L60 Temporal | 0.01 | 40 | 43 | 37493.7 | 0.10132 | 1.2e-7 | 8.0e-4 |
| L60 Temporal | 0.1 | 90 | 99 | 35836.7 | 0.10021 | 6.4e-8 | 8.7e-4 |
| L60 Temporal | **1.0** | 160 | 179 | 35347.0 | **0.10015** | 1.1e-8 | 4.0e-4 |
| L60 Full | 0.001 | 37 | 41 | 40330.9 | 0.09485 | 3.1e-8 | 5.4e-4 |
| L60 Full | 0.01 | 96 | 108 | 34851.1 | 0.09327 | 3.8e-8 | 5.6e-4 |
| L60 Full | 0.1 | 251 | 280 | 33331.3 | 0.09212 | 4.4e-9 | 3.7e-4 |
| L60 Full | **1.0** | 641 | 712 | 32991.8 | **0.09199** | 8.4e-8 | 8.4e-4 |

Relative event balance \(\lvert\sum\hat h - n_{\mathrm{events}}\rvert / n_{\mathrm{events}}\) is \(\lesssim 10^{-6}\) everywhere. No candidate was silently promoted while under-converged.

### Prior objective comparison (selected C)

| Model | Prior SAGA \(J\) | Corrected \(J\) | Δ |
|---|---:|---:|---:|
| L30 Temporal C=0.01 | 63423.7 | 63409.6 | −14.1 |
| L30 Full C=0.001 | 70910.4 | 67199.0 | **−3711** |
| L60 Temporal C=1.0 | 35350.1 | 35347.0 | −3.1 |
| L60 Full C=1.0 | 33066.1 | 32991.8 | −74.2 |

Corrected solutions are never worse than prior feasible snapshots for the same design/C.

Independent synthetic validation (tests): finite-difference gradients, sklearn L-BFGS agreement on small data, intercept-only balance, constant-one column → zero coef, redundant entitlement indicators, sparse/dense agreement, summed vs averaged scaling, L2∝1/C.

---

## 6. Regularization search and selected models

Selection rule unchanged. Complete grid above.

**Neighbor practicality**

- L30 Full: C=0.001 clearly best on MeanDailyBrier; C=0.01 is +0.0026 worse — boundary selection remains meaningful, not a numerical artifact.
- L60 Temporal: C=1.0 vs C=0.1 differs by ~6e-5 on MeanDailyBrier — boundary selection remains, but the practical difference is negligible.
- L60 Full: C=1.0 edges C=0.1 by ~1.3e-4 — again a soft boundary.
- No grid expansion was performed.

Persisted selected objects under `data/interim/m3_corrected/model_L*_*.joblib` reload and reproduce stored validation survival within sampling checks (pipeline records `reproduction_max_abs_diff_sample2000`).

---

## 7. Original versus corrected predictive results

All four selected C values are **unchanged**, so prediction changes are numerical correction at the same regularization strength (no additional C-selection effect).

| Model | Mean \|ΔS(H150)\| | Median | p95 | Max | Share \|>1pp\| | Share \|>5pp\| | Share \|>10pp\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| L30 Temporal | 0.0015 | 0.0007 | 0.0026 | 0.0065 | 0% | 0% | 0% |
| L30 Full | **0.0289** | 0.0281 | 0.0713 | **0.324** | **78.7%** | 9.1% | 3.1% |
| L60 Temporal | 0.0006 | 0.0007 | 0.0012 | 0.0028 | 0% | 0% | 0% |
| L60 Full | 0.0109 | 0.0115 | 0.0213 | 0.258 | 54.3% | 0.7% | 0.1% |

Primary metrics (validation):

| Landmark | Model | Orig MDB | Corr MDB | Orig H150 AUC | Corr H150 AUC | Orig H150 gap (pp) | Corr H150 gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| L30 | Temporal | 0.13808 | 0.13788 | 0.755 | 0.755 | −6.13 | −6.03 |
| L30 | Full | 0.12823 | **0.12770** | 0.775 | **0.781** | −5.31 | **−2.71** |
| L60 | Temporal | 0.10012 | 0.10015 | 0.666 | 0.668 | −6.31 | −6.34 |
| L60 | Full | 0.09206 | **0.09199** | 0.771 | **0.793** | −1.36 | **−0.73** |

Ranking conclusions are unchanged; Full’s discrimination and aggregate calibration improve after correction, especially at L30.

---

## 8. Corrected calibration and risk stratification

Signed gap = mean predicted survival − observed survival (pp). Negative ⇒ underpredict survival.

### Calibration-in-the-large (corrected)

**L30**

| Checkpoint | KM | Temporal | Full | Full ECE | Full max \|group gap\| |
|---|---:|---:|---:|---:|---:|
| Day 0 | −2.96 | +1.05 | +1.12 | 0.015 | 0.080 |
| H90 | −1.12 | −5.63 | −2.11 | 0.085 | 0.299 |
| H120 | −0.79 | −5.21 | −1.73 | 0.101 | 0.311 |
| H150 | −1.24 | −6.03 | **−2.71** | **0.115** | **0.306** |

**L60**

| Checkpoint | KM | Temporal | Full | Full ECE | Full max \|group gap\| |
|---|---:|---:|---:|---:|---:|
| Day 0 | +0.08 | +0.77 | +0.74 | 0.008 | 0.074 |
| H90 | +0.79 | −2.84 | +0.83 | 0.061 | 0.320 |
| H120 | +1.00 | −4.63 | −0.03 | 0.081 | 0.418 |
| H150 | +0.45 | −6.34 | **−0.73** | **0.097** | **0.406** |

Aggregate Full calibration is closer to KM-like levels at H150, but **local reliability remains poor**.

### Risk capture @ H150 (Full)

| Landmark | @5% | @10% | @20% | @30% |
|---|---:|---:|---:|---:|
| L30 | 0.114 (lift 2.28) | 0.228 (2.28) | **0.445 (2.22)** | 0.596 (1.99) |
| L60 | 0.144 (2.87) | 0.282 (2.82) | **0.507 (2.53)** | 0.672 (2.24) |

Targeting utility is essentially unchanged vs original M3.C (L30 Full @20% was ≈0.444; L60 ≈0.51).

### Fixed historical tied feature patterns (membership by features, not recalculated bins)

| Pattern | n | Orig gap (pp) | Corr gap (pp) |
|---|---:|---:|---:|
| L30 Full tied `r=1` (underpredict S) | 6316 | −23.21 | −22.02 |
| L30 Full atom `r=3` (overpredict S) | 728 | +70.53 | +71.95 |
| L30 Full tied `r=31` | 11459 | −13.54 | −10.24 |
| L60 Full atom `r=1`, d=28 (overpredict S) | 363 | +87.21 | +88.79 |
| L60 Full tied `r=2`, d=29 | 5820 | −11.77 | −10.21 |
| L60 Full tied `r=1`, d=30 | 11444 | −11.72 | −10.19 |

**Severe opposite-signed local errors remain** after numerical correction. Underprediction gaps shrink slightly; some overprediction atoms worsen slightly. This is not fixed by accurate optimization.

L60 Full `r=0` H150 (full validation, n=3159): original gap **+21.52 pp** → corrected **+22.41 pp** (still severe).

---

## 9. Subgroup and temporal diagnostics

Prespecified subgroups (acquisition cohort, plan duration, auto-renew, remaining-entitlement timing, structured eligibility) were recomputed with the original M3.C machinery (`artifacts/m3_corrected/subgroups.json`).

Qualitative pattern is unchanged: Full remains best on MeanDailyBrier within structured and most plan/auto-renew slices; Temporal remains poorly calibrated at longer residual days; entitlement-centered heterogeneity persists.

Temporal figures: `daily_brier_L*.png`, `calibration_gap_over_time_L*.png`, `survival_curves_L*.png`.

---

## 10. Paired bootstrap uncertainty

Identical protocol: 1,000 customer-level replicates, seed **20251215**, paired within landmark.

| Contrast (MDB improvement) | L30 point | L30 95% CI | L60 point | L60 95% CI |
|---|---:|---:|---:|---:|
| Temporal over KM | 0.0180 | [0.0172, 0.0189] | 0.0021 | [0.0015, 0.0026] |
| Full over KM | 0.0282 | [0.0270, 0.0294] | 0.0102 | [0.0094, 0.0111] |
| Full over Temporal | 0.0102 | [0.0093, 0.0110] | 0.0082 | [0.0074, 0.0089] |

All primary improvements remain significant under the original paired bootstrap definition.

---

## 11. Structured CLV readiness

Structured-comparator population (M1.C eligibility; monetary contract unchanged; no CLV modeling):

| Landmark | n | Full MDB | Full H150 AUC | Full H150 gap (pp) | Full H150 ECE | Full H90 / H120 / H150 gaps (pp) |
|---|---:|---:|---:|---:|---:|---|
| L30 | 56,571 | 0.1388 | 0.758 | −2.88 | 0.127 | −1.91 / −1.88 / −2.88 |
| L60 | 48,208 | 0.1017 | 0.763 | −0.74 | 0.109 | +0.91 / −0.02 / −0.74 |

Structured `r=0` vs `r>0` (Full H150):

| Landmark | Group | n | Gap (pp) |
|---|---|---:|---:|
| L30 | r=0 | 12,488 | −3.23 |
| L30 | r>0 | 44,083 | −2.78 |
| L60 | r=0 | 3,136 | **+22.50** |
| L60 | r>0 | 45,072 | −2.36 |

Structured readiness conclusion is unchanged in spirit: prefer Full curves as relative risk inputs; do **not** treat absolute H150 probabilities as well calibrated—especially L60 `r=0`.

---

## 12. Remaining limitations

**Unchanged conclusions**

- Nested Full ≻ Temporal ≻ KM on MeanDailyBrier.
- Selected C values (including boundary selections).
- Useful risk capture / lift for prioritization.
- Decision B and frozen evaluation protocol remain binding.
- Validation ≠ held-out; temporal generalization risk remains.

**Materially affected by numerical correction**

- L30 Full training objective and intercept/feature stationarity.
- L30 Full aggregate H150 calibration gap (roughly halved).
- L30/L60 Full H150 ROC AUC (improved).
- Authoritative intercepts/coefficients (use corrected persisted objects only).

**Remaining statistical / model-form limitations (not numerical)**

- Large H150 ECE and max group gaps.
- Opposite-signed tied customer-feature atoms.
- L60 Full `r=0` survival overprediction (~+22 pp).
- Soft L60 regularization boundary (C=1 vs 0.1 nearly tied on MDB).
- No recalibration, interactions, or extended horizon in this milestone.

---

## 13. Reproduction, runtime, tests, changed files

```bash
uv sync --extra dev
# Requires approved M3.A inputs (and optional historical M3.B artifacts for comparisons/init)
MPLCONFIGDIR=/tmp/mpl mkdir -p artifacts/m3_corrected/private
uv run python scripts/run_m3_corrected.py
uv run pytest -q
```

Does **not** require re-running original SAGA M3.B for the corrected grid (rebuilds designs from M3.A). Historical SAGA artifacts are used only for original-vs-corrected comparisons and optional warm starts.

**Runtime:** ≈1,181 s for the completed full pipeline.

**Tests:** `uv run pytest -q` → **141 passed** (`tests/test_m3_corrected.py` plus the existing suite).

**Primary new / touched paths (do not stage/commit unless requested):**

- `configs/m3_corrected.json`
- `scripts/run_m3_corrected.py`
- `src/customer_intelligence/m3_corrected/` (`config`, `design_reduce`, `optimize`, `pipeline`, `tied_patterns`)
- `tests/test_m3_corrected.py`
- `src/customer_intelligence/m3_numerical_review/objective.py` (expose `feature_grad_sum` for checks)
- `docs/milestone_reports/m3_corrected_report.md`
- `artifacts/m3_corrected/*`, `data/interim/m3_corrected/*` (local)

Historical M3.B / M3.C / numerical-review artifacts were **not** overwritten.

---

## 14. Recommendation for M3 closure and M4

**Recommendation (for owner decision):**

1. Treat **corrected** selected models and predictions as the superseding technical inputs for any subsequent survival→CLV work, while retaining original M3.B/C and numerical-review artifacts as historical record.
2. **Close M3** on the basis that the original experimental ranking is numerically confirmed and optimization integrity is restored.
3. **Do not** open a recalibration or feature-expansion milestone solely to chase residual ECE before deciding M4 scope; those residuals are model-form issues documented here.
4. If proceeding to M4, carry forward explicit limitations: absolute H150 probabilities remain miscalibrated locally; L60 `r=0` is especially biased; horizon beyond H150 is unsupported.

Stop here for owner review. No automatic progression to another milestone.
