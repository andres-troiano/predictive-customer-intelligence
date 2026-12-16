# M3.C diagnostic supplement (owner review)

**Purpose:** Detailed inspection of calibration findings before deciding whether to close M3 or open a bounded M3.D calibration investigation.  
**Scope:** Frozen M3.B predictions and M3.C artifacts only. No retraining, recalibration, hyperparameter changes, or held-out use.  
**Machine-readable extract:** `artifacts/m3c/diagnostic_supplement_data.json`  
**Historical report unchanged:** `docs/milestone_reports/m3c_report.md`

Cross-check vs M3.C artifacts: ECE, max absolute group gaps, and L60 `r=0` H150 Full gap (**+21.52 pp**) reproduce exactly. No reporting discrepancies found.

---

## 1. H150 calibration tables

Equal-frequency, tie-preserving bins (~10). Sorted by increasing predicted survival.  
ECE contribution = \((n_g / N) \times |\widehat{S}_g - \bar{Y}_g|\).

### 1.1 L30 — Logistic Full (N = 62,973)

| Group | n | Share | Pred min | Pred max | Mean pred | Obs S | Gap (pp) | \|Gap\| (pp) | Churn events | ECE contrib |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6252 | 9.93% | ≈0 | 0.3559 | 0.2147 | 0.3770 | −16.23 | 16.23 | 3895 | 0.01612 |
| 1 | 6064 | 9.63% | 0.3560 | 0.3786 | 0.3680 | 0.4133 | −4.52 | 4.52 | 3558 | 0.00435 |
| 2 | 6298 | 10.00% | 0.3788 | 0.5709 | 0.4345 | 0.5351 | −10.06 | 10.06 | 2928 | 0.01006 |
| 3 | 2464 | 3.91% | 0.5710 | 0.6860 | 0.6386 | 0.7626 | −12.40 | 12.40 | 585 | 0.00485 |
| 4 | 6316 | 10.03% | 0.6860 | 0.6860 | 0.6860 | 0.9181 | −23.21 | 23.21 | 517 | 0.02328 |
| **5** | **5956** | **9.46%** | **0.6862** | **0.7305** | **0.7072** | **0.4004** | **+30.68** | **30.68** | **3571** | **0.02901** |
| 6 | 1578 | 2.51% | 0.7314 | 0.8616 | 0.7874 | 0.6445 | +14.29 | 14.29 | 561 | 0.00358 |
| 7 | 11459 | 18.20% | 0.8617 | 0.8617 | 0.8617 | 0.9970 | −13.54 | 13.54 | 34 | 0.02463 |
| 8 | 1416 | 2.25% | 0.8617 | 0.8734 | 0.8701 | 0.7076 | +16.24 | 16.24 | 414 | 0.00365 |
| 9 | 15170 | 24.09% | 0.8735 | 1.0000 | 0.8980 | 0.9230 | −2.50 | 2.50 | 1168 | 0.00602 |

**Extreme group (max \|gap\| ≈ 31 pp):** Group 5. Denominator n = 5,956 (not small). Mean pred 0.707 vs observed 0.400 → **overprediction of survival** (+30.68 pp). Prediction range 0.686–0.730. Observed churn 3,571.  
Composition: mostly short remaining entitlement (`r∈[1,30]` ≈ 72%; `r=0` ≈ 21%).

**Adjacent contrast:** Group 4 is a pure tied block at Ŝ ≈ 0.686 with **all** customers at `r=1`, n = 6,316, observed S = 0.918 (−23.21 pp). Same predicted level, opposite error direction vs Group 5 → genuine within-bin heterogeneity / ranking failure, not rounding.

**Verification (Full):** group n sum = 62,973; weighted mean pred = 0.673312 = population mean; weighted obs S = 0.726375 = population; weighted signed gap = −0.053063 = aggregate gap; weighted \|gap\| = **ECE = 0.125560** (matches M3.C).

### 1.2 L30 — Logistic Temporal (N = 62,973)

| Group | n | Share | Pred min | Pred max | Mean pred | Obs S | Gap (pp) | \|Gap\| (pp) | Churn | ECE contrib |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12489 | 19.83% | 0.4994 | 0.4994 | 0.4994 | 0.3796 | +11.97 | 11.97 | 7748 | 0.02375 |
| 1 | 8947 | 14.21% | 0.5133 | 0.5133 | 0.5133 | 0.8170 | −30.37 | 30.37 | 1637 | 0.04315 |
| 2 | 6273 | 9.96% | 0.5466 | 0.5808 | 0.5713 | 0.2941 | +27.72 | 27.72 | 4428 | 0.02761 |
| 3 | 1281 | 2.03% | 0.5844 | 0.6878 | 0.6421 | 0.6479 | −0.59 | 0.59 | 451 | 0.00012 |
| 4 | 15764 | 25.03% | 0.6898 | 0.6898 | 0.6898 | 0.9598 | −27.01 | 27.01 | 633 | 0.06760 |
| 5 | 597 | 0.95% | 0.6927 | 0.8067 | 0.7444 | 0.6131 | +13.13 | 13.13 | 231 | 0.00125 |
| 6 | 11398 | 18.10% | 0.8076 | 0.8076 | 0.8076 | 0.8542 | −4.66 | 4.66 | 1662 | 0.00844 |
| 7 | 6224 | 9.88% | 0.8198 | 1.0000 | 0.9840 | 0.9291 | +5.48 | 5.48 | 441 | 0.00542 |

ECE = 0.177338; max \|gap\| = 0.3037 (Group 1). Large tied blocks dominate Temporal ECE. Verification identities hold (weighted means/gaps match population).

### 1.3 L60 — Logistic Full (N = 55,224)

| Group | n | Share | Pred min | Pred max | Mean pred | Obs S | Gap (pp) | \|Gap\| (pp) | Churn | ECE contrib |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5523 | 10.00% | ≈0 | 0.5646 | 0.4127 | 0.5175 | −10.48 | 10.48 | 2665 | 0.01048 |
| 1 | 5522 | 10.00% | 0.5647 | 0.6271 | 0.5979 | 0.6110 | −1.31 | 1.31 | 2148 | 0.00131 |
| 2 | 5503 | 9.96% | 0.6272 | 0.8700 | 0.7720 | 0.6573 | +11.47 | 11.47 | 1886 | 0.01143 |
| **3** | **1278** | **2.31%** | **0.8700** | **0.8785** | **0.8720** | **0.3005** | **+57.15** | **57.15** | **894** | **0.01323** |
| 4 | 5820 | 10.54% | 0.8785 | 0.8785 | 0.8785 | 0.9962 | −11.77 | 11.77 | 22 | 0.01240 |
| 5 | 86 | 0.16% | 0.8785 | 0.8805 | 0.8794 | 0.5698 | +30.96 | 30.96 | 37 | 0.00048 |
| 6 | 11444 | 20.72% | 0.8805 | 0.8805 | 0.8805 | 0.9977 | −11.72 | 11.72 | 26 | 0.02430 |
| 7 | 5434 | 9.84% | 0.8806 | 0.9039 | 0.8948 | 0.8184 | +7.65 | 7.65 | 987 | 0.00753 |
| **8** | **453** | **0.82%** | **0.9039** | **0.9124** | **0.9056** | **0.5563** | **+34.93** | **34.93** | **201** | **0.00287** |
| 9 | 14161 | 25.64% | 0.9125 | 1.0000 | 0.9530 | 0.9556 | −0.26 | 0.26 | 629 | 0.00066 |

**Extreme gaps > 50 pp:** Group 3, n = 1,278 (adequate). Mean pred 0.872 vs obs 0.300 → **+57.15 pp** (overpredict survival). Narrow pred range 0.870–0.879. Churn events 894. Composition: `r=0` ≈ 32%, `r∈[1,30]` ≈ 67%.  
Group 8 (+34.9 pp, n = 453) is secondary; Group 5 (+31.0 pp, **n = 86**) is smaller and more unstable—do not overweight.

**Tied contrast:** Group 4 is a pure tie at 0.8785 with all `r=2`, obs S = 0.996 (−11.8 pp)—again opposite signed error at nearly the same predicted level as Groups 3/5.

**Verification (Full):** n sum = 55,224; weighted identities hold; ECE = **0.084674**; max \|gap\| = **0.571487** (matches M3.C).

### 1.4 L60 — Logistic Temporal (N = 55,224)

| Group | n | Share | Pred min | Pred max | Mean pred | Obs S | Gap (pp) | \|Gap\| (pp) | Churn | ECE contrib |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5515 | 9.99% | 0.6196 | 0.6791 | 0.6679 | 0.5732 | +9.47 | 9.47 | 2354 | 0.00946 |
| 1 | 158 | 0.29% | 0.6809 | 0.6809 | 0.6809 | 0.5443 | +13.66 | 13.66 | 72 | 0.00039 |
| 2 | 9161 | 16.59% | 0.6846 | 0.6846 | 0.6846 | 0.8646 | −18.01 | 18.01 | 1240 | 0.02987 |
| 3 | 4073 | 7.38% | 0.6848 | 0.7158 | 0.6865 | 0.4942 | +19.23 | 19.23 | 2060 | 0.01418 |
| 4 | 18781 | 34.01% | 0.7182 | 0.7182 | 0.7182 | 0.9037 | −18.55 | 18.55 | 1808 | 0.06310 |
| 5 | 2006 | 3.63% | 0.7235 | 0.8654 | 0.7825 | 0.5528 | +22.97 | 22.97 | 897 | 0.00834 |
| 6 | 8083 | 14.64% | 0.8711 | 0.8711 | 0.8711 | 0.9626 | −9.15 | 9.15 | 302 | 0.01340 |
| 7 | 5523 | 10.00% | 0.8893 | 1.0000 | 0.9714 | 0.8620 | +10.94 | 10.94 | 762 | 0.01094 |
| 8 | 1924 | 3.48% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.00 | 0 | 0.00000 |

ECE = 0.149677; max \|gap\| = 0.2297. Verification identities hold.

---

## 2. Entitlement subgroup diagnostics (Logistic Full, H150)

### 2.1 L30

| Subgroup | n | Share | Mean pred | Obs S | Gap (pp) | Obs churn | Exp churn | H150 Brier | MeanDailyBrier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r = 0 | 12489 | 19.8% | 0.3466 | 0.3796 | −3.30 | 7748 | 8160.1 | 0.2513 | 0.2520 |
| 1 ≤ r ≤ 30 | 27324 | 43.4% | 0.6849 | 0.7079 | −2.30 | 7981 | 8608.8 | 0.1934 | 0.1511 |
| 31 ≤ r ≤ D | 17913 | 28.4% | 0.8149 | 0.9162 | −10.12 | 1502 | 3315.3 | 0.0842 | 0.0424 |
| r > D | 5247 | 8.3% | 0.9069 | 1.0000 | −9.31 | 0 | 488.4 | 0.0206 | 0.0078 |
| Unknown r | 0 | — | — | — | — | — | — | — | — |

### 2.2 L60

| Subgroup | n | Share | Mean pred | Obs S | Gap (pp) | Obs churn | Exp churn | H150 Brier | MeanDailyBrier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **r = 0** | **3159** | **5.7%** | **0.7043** | **0.4891** | **+21.52** | **1614** | **934.1** | **0.3687** | **0.2871** |
| 1 ≤ r ≤ 30 | 36397 | 65.9% | 0.7865 | 0.8125 | −2.60 | 6823 | 7769.7 | 0.1355 | 0.1035 |
| 31 ≤ r ≤ D | 9751 | 17.7% | 0.8428 | 0.8915 | −4.87 | 1058 | 1532.6 | 0.0779 | 0.0420 |
| r > D | 5917 | 10.7% | 0.9982 | 1.0000 | −0.18 | 0 | 10.7 | 0.00002 | 0.000006 |
| Unknown r | 0 | — | — | — | — | — | — | — | — |

### 2.3 L60 `r = 0` temporal evolution (Full, n = 3,159)

| Residual day | Acq. age | Mean pred | Obs S | Gap (pp) | Exp churn | Obs churn |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 60 | 0.8267 | 0.7142 | **+11.26** | 547.4 | 903 |
| 7 | 67 | 0.8209 | 0.7135 | +10.74 | 565.8 | 905 |
| 30 | 90 | 0.8035 | 0.7119 | +9.15 | 620.8 | 910 |
| 60 | 120 | 0.7496 | 0.5192 | **+23.04** | 791.2 | 1519 |
| 90 (H150) | 150 | 0.7043 | 0.4891 | **+21.52** | 934.1 | 1614 |

**Finding:** The +21.5 pp H150 gap is **not** only a day-0 expiration miss. Day 0 already under-predicts churn by ~356 events (+11 pp survival gap). Observed survival then falls sharply between days 30 and 60 while predicted survival declines more slowly, widening the gap to ~+23 pp before a slight terminal improvement to +21.5 pp.

### 2.4 L30 `r = 0` comparison (Full, n = 12,489)

| Residual day | Acq. age | Mean pred | Obs S | Gap (pp) | Exp churn | Obs churn |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30 | 0.7137 | 0.6536 | +6.00 | 3576 | 4326 |
| 7 | 37 | 0.6808 | 0.6533 | +2.75 | 3986 | 4330 |
| 30 | 60 | 0.5916 | 0.6513 | −5.97 | 5101 | 4355 |
| 60 | 90 | 0.4893 | 0.4982 | −0.89 | 6378 | 6267 |
| 90 | 120 | 0.4098 | 0.4323 | −2.25 | 7371 | 7090 |
| 120 (H150) | 150 | 0.3466 | 0.3796 | −3.30 | 8160 | 7748 |

At L30, `r=0` starts with mild overprediction of survival at day 0, then flips toward underprediction of survival by day 30; terminal gap is modest (−3.3 pp)—**qualitatively different** from L60 `r=0`.

---

## 3. Structured comparator — Logistic Full

Counts reconcile: L30 n = 56,571; L60 n = 48,208.

### 3.1 Aggregate gaps and ECE

| Landmark | H90 gap (pp) | H120 gap (pp) | H150 gap (pp) | H150 ECE | H150 max \|group gap\| |
|---|---:|---:|---:|---:|---:|
| L30 | −3.32 | −3.57 | −4.83 | 0.1356 | 0.3393 |
| L60 | +0.13 | −0.82 | −1.46 | 0.0952 | 0.5582 |

### 3.2 L30 structured H150 reliability (Full)

| Group | n | Share | Pred min–max | Mean pred | Obs S | Gap (pp) | Churn | ECE contrib |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 5638 | 9.97% | ≈0–0.351 | 0.2084 | 0.3712 | −16.28 | 3545 | 0.01623 |
| 1 | 5382 | 9.51% | 0.351–0.373 | 0.3663 | 0.4060 | −3.97 | 3197 | 0.00378 |
| 2 | 5658 | 10.00% | 0.373–0.544 | 0.4020 | 0.4639 | −6.19 | 3033 | 0.00620 |
| 3 | 3046 | 5.38% | 0.544–0.686 | 0.6211 | 0.7925 | −17.15 | 632 | 0.00923 |
| 4 | 6316 | 11.16% | 0.686–0.686 | 0.6860 | 0.9181 | −23.21 | 517 | 0.02591 |
| 5 | 5640 | 9.97% | 0.686–0.730 | 0.7072 | 0.3679 | **+33.93** | 3565 | 0.03382 |
| 6 | 1075 | 1.90% | 0.731–0.862 | 0.7714 | 0.4874 | +28.39 | 551 | 0.00540 |
| 7 | 11459 | 20.26% | 0.862–0.862 | 0.8617 | 0.9970 | −13.54 | 34 | 0.02742 |
| 8 | 1255 | 2.22% | 0.862–0.873 | 0.8703 | 0.6701 | +20.01 | 414 | 0.00444 |
| 9 | 11102 | 19.62% | 0.873–1.000 | 0.8788 | 0.8949 | −1.61 | 1167 | 0.00316 |

### 3.3 L60 structured H150 reliability (Full)

| Group | n | Share | Pred min–max | Mean pred | Obs S | Gap (pp) | Churn | ECE contrib |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 4807 | 9.97% | ≈0–0.568 | 0.4155 | 0.5182 | −10.27 | 2316 | 0.01024 |
| 1 | 4821 | 10.00% | 0.568–0.618 | 0.5972 | 0.6125 | −1.53 | 1868 | 0.00153 |
| 2 | 4695 | 9.74% | 0.618–0.848 | 0.7370 | 0.7372 | −0.02 | 1234 | 0.00002 |
| **3** | **2411** | **5.00%** | **0.848–0.879** | **0.8668** | **0.3086** | **+55.82** | **1667** | **0.02792** |
| 4 | 5820 | 12.07% | 0.879–0.879 | 0.8785 | 0.9962 | −11.77 | 22 | 0.01421 |
| 5 | 85 | 0.18% | 0.879–0.880 | 0.8794 | 0.5647 | +31.47 | 37 | 0.00055 |
| 6 | 11444 | 23.74% | 0.880–0.880 | 0.8805 | 0.9977 | −11.72 | 26 | 0.02783 |
| 7 | 4651 | 9.65% | 0.881–0.898 | 0.8938 | 0.8366 | +5.72 | 760 | 0.00552 |
| 8 | 1227 | 2.55% | 0.898–0.912 | 0.9028 | 0.6544 | +24.84 | 424 | 0.00632 |
| 9 | 8247 | 17.11% | 0.913–1.000 | 0.9207 | 0.9270 | −0.63 | 602 | 0.00107 |

### 3.4 Structured by entitlement (H150 Full)

| Landmark | Slice | n | Share of structured | Mean pred | Obs S | Gap (pp) | Obs churn | Exp churn | H150 Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L30 | r = 0 | 12488 | 22.1% | 0.3466 | 0.3796 | −3.30 | 7747 | 8159.4 | 0.2513 |
| L30 | r > 0 | 44083 | 77.9% | 0.7453 | 0.7979 | −5.26 | 8908 | 11226.2 | 0.1466 |
| L60 | r = 0 | 3136 | 6.5% | 0.7059 | 0.4898 | **+21.61** | 1600 | 922.4 | 0.3684 |
| L60 | r > 0 | 45072 | 93.5% | 0.8062 | 0.8368 | −3.06 | 7356 | 8736.7 | 0.1195 |

Structured-population extreme groups mirror the full validation pattern. L60 structured `r=0` reproduces the +21.6 pp anomaly.

---

## 4. Coefficient interpretation (selected Logistic Full)

From persisted `data/interim/m3b/model_L{30,60}_full.joblib`. Residual-day dummies excluded from the ranked customer-feature lists below.  
**Conventions:** numeric features standardized on train (coef = per 1 SD); `residual_day` reference = day 0; `observable_plan_days` one-hot vs omitted train reference; L2-shrunk; **not causal**.

**Dependent encodings:** when `r` is known, `{day_before, day_equals, day_after}` are mutually exclusive; together with `r_known` and scaled `remaining_entitlement_days` they are not independently identifiable contrasts. Missingness indicator columns at 0 are inert.

### 4.1 L30 Full (C = 0.001; intercept = −4.362)

**Largest positive non-residual-day**

| Feature | Coef | exp(coef) |
|---|---:|---:|
| day_equals_entitlement_end | 1.888 | 6.61 |
| n_cancel_events_observed | 0.233 | 1.26 |
| days_since_last_payment | 0.162 | 1.18 |
| registration_to_acquisition_days | 0.076 | 1.08 |
| observable_plan_days__OTHER | 0.004 | 1.00 |
| (several `__missing` columns) | 0.000 | 1.00 |

**Largest negative non-residual-day**

| Feature | Coef | exp(coef) |
|---|---:|---:|
| day_after_entitlement_end | −2.147 | 0.117 |
| r_known | −2.050 | 0.129 |
| day_before_entitlement_end | −1.791 | 0.167 |
| observable_is_auto_renew | −0.559 | 0.572 |
| observable_plan_days__31 | −0.535 | 0.585 |
| observable_plan_days__30 | −0.500 | 0.607 |
| remaining_entitlement_days | −0.400 | 0.670 |
| observable_plan_days__195 | −0.378 | 0.686 |
| cum_observed_payment_amount_ntd | −0.284 | 0.753 |
| observable_plan_days__0 | −0.281 | 0.755 |

**Focus features:** auto-renew −0.559; cancel count +0.233; days since payment +0.162; days since transaction −0.082; renewal-like −0.207.

### 4.2 L60 Full (C = 1.0; intercept = −4.849)

**Largest positive non-residual-day**

| Feature | Coef | exp(coef) |
|---|---:|---:|
| day_equals_entitlement_end | 3.357 | 28.71 |
| days_since_last_payment | 0.456 | 1.58 |
| observable_plan_days__100 | 0.424 | 1.53 |
| n_cancel_events_observed | 0.230 | 1.26 |
| observable_plan_days__60 | 0.229 | 1.26 |
| n_observed_payments | 0.195 | 1.21 |
| observable_plan_days__90 | 0.165 | 1.18 |
| observable_plan_days__NA / plan_ambiguous | 0.145 | 1.16 |

**Largest negative non-residual-day**

| Feature | Coef | exp(coef) |
|---|---:|---:|
| day_before_entitlement_end | −3.738 | 0.024 |
| r_known | −1.917 | 0.147 |
| day_after_entitlement_end | −1.537 | 0.215 |
| days_since_last_transaction | −1.238 | 0.290 |
| n_renewal_like_events_observed | −1.184 | 0.306 |
| observable_plan_days__195 | −0.864 | 0.422 |
| remaining_entitlement_days | −0.791 | 0.453 |
| observable_is_auto_renew | −0.734 | 0.480 |
| observable_plan_days__180 | −0.532 | 0.588 |
| mean_eligible_payment_amount_ntd | −0.450 | 0.637 |

**Focus features:** auto-renew −0.734; cancel +0.230; days since payment +0.456; days since transaction −1.238; renewal-like −1.184.

---

## 5. Prediction saturation (numeric)

### L30 (N = 62,973)

| Spec | Exact 0 | Exact 1 | S < 0.001 | S > 0.999 | Among S>0.999: n with r>D | Among S>0.999: obs churn |
|---|---:|---:|---:|---:|---:|---:|
| Temporal | 0 (0.000%) | 1 (0.0016%) | 0 (0.000%) | 2941 (4.670%) | 2941 / 2941 (100%) | 0 |
| Full | 0 (0.000%) | 1 (0.0016%) | 24 (0.038%) | 10 (0.016%) | 10 / 10 (100%) | 0 |

### L60 (N = 55,224)

| Spec | Exact 0 | Exact 1 | S < 0.001 | S > 0.999 | Among S>0.999: n with r>D | Among S>0.999: obs churn |
|---|---:|---:|---:|---:|---:|---:|
| Temporal | 0 (0.000%) | 3 (0.0054%) | 0 (0.000%) | 5904 (10.691%) | 5904 / 5904 (100%) | 0 |
| Full | 0 (0.000%) | 3 (0.0054%) | 7 (0.013%) | 3167 (5.735%) | 3160 / 3167 (99.78%) | 4 |

Near-one mass is entitlement-driven (`r > D`), with essentially no observed churn in those cells. Not a numerical defect.

---

## 6. Existing figure paths

| Figure | Paths |
|---|---|
| H150 reliability | `artifacts/m3c/figures/reliability_h150_L30.png`, `artifacts/m3c/figures/reliability_h150_L60.png` |
| Signed calibration gap over residual time | `artifacts/m3c/figures/calibration_gap_over_time_L30.png`, `artifacts/m3c/figures/calibration_gap_over_time_L60.png` |
| Observed vs expected event mass | `artifacts/m3c/figures/daily_event_mass_L30.png`, `artifacts/m3c/figures/daily_event_mass_L60.png` |
| Structured comparator survival | `artifacts/m3c/figures/structured_survival_L30.png`, `artifacts/m3c/figures/structured_survival_L60.png` |

Figures were not regenerated.

---

## 7. Mechanism assessment

**Empirical findings**

1. Aggregate H150 gaps are moderate (Full −5.3 pp L30; −1.4 pp L60), but **group-level ECE is large** because large bins have opposite-signed errors at similar predicted levels (especially tied entitlement slices).
2. Extreme max \|gap\| values are **real**: L30 Full Group 5 (n≈6k, +30.7 pp); L60 Full Group 3 (n≈1.3k, +57.2 pp). Not rounding or empty bins. Some secondary extremes (e.g. L60 Group 5, n=86) are less stable.
3. Errors are **localized by entitlement structure** (short-r / tied-r blocks; L60 `r=0` +21.5 pp) **and accumulate over residual time** (L30 Full material gap by day ~14; L60 `r=0` widens sharply by day 60).
4. Structured comparator inherits the same local failures; aggregate structured gaps remain similar to the full population.
5. Saturation at S≈1 is explained by `r > D` with zero observed churn.

**Not supported as sole mechanisms**

- Pure global probability-level shift (would not produce large opposite-signed adjacent bins).
- Pure over-dispersion alone (tied blocks at identical predictions show heterogeneous outcomes → insufficient local ranking / feature separation).

**Working hypothesis (not proven):** combination of (a) entitlement-tied prediction atoms that mix customers with very different subsequent risks, (b) imperfect post-expiration / mid-horizon hazard dynamics (especially L60 `r=0`), and (c) a mild global underprediction of survival at longer horizons on L30.

**For the close-M3 vs M3.D decision:** ranking/Brier gains remain intact; absolute probability use for M4 is the risk. A bounded calibration investigation is justified if M4 will treat Full probabilities as calibrated levels rather than ranking scores—particularly for L60 expire-on-landmark and mid-prediction H150 strata. No corrective procedure was implemented here.
