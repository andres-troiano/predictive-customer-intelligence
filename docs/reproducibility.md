# Reproducing the Analysis

This guide describes how to set up the environment, obtain licensed source data, and run the analytical pipelines that support the published results. Methodological definitions appear in the [methodology chapters](methodology/data_and_population.md). Aggregate scientific findings are summarized in the [research chapters](research/customer_value_results.md).

Executable script names retain internal stage identifiers where they are part of the repository layout; they are technical entry points, not a required reading order for the scientific narrative.

## A. Two reproduction modes

| Mode | Intent | Status |
|---|---|---|
| **Published aggregates** | Recompute or inspect reviewed aggregate metrics and figures from frozen intermediate artifacts | Supported for stages that have been run locally; public prose cites held-out aggregates from the completed final evaluation |
| **Full experimental reproduction** | Clean clone → download Competition Data → rebuild interim tables → refit → rescore → re-evaluate | Partially supported by scripts below; **not claimed** as independently verified end-to-end on a fresh machine during documentation preparation |

Do **not** delete or override an existing **prediction freeze** solely to “reproduce” held-out scores. The authoritative held-out evaluation joins frozen, outcome-blind predictions to labels under a fixed evaluation specification. Regenerating freeze artifacts changes digests and is a separate verification workflow.

## B. Requirements

| Requirement | Detail |
|---|---|
| Python | ≥ 3.11 |
| Environment manager | [`uv`](https://docs.astral.sh/uv/) |
| Core libraries | Declared in `pyproject.toml` / locked in `uv.lock` (DuckDB, pandas, NumPy, SciPy, scikit-learn, matplotlib, dbt-duckdb, …) |
| Dev tests | `pytest` via `uv sync --extra dev` |
| OS | Developed on macOS; other Unix-like systems expected to work with the same Python stack |

**Resources (approximate, development machine; not a universal guarantee):**

| Stage | Approximate wall time | Notes |
|---|---|---|
| Payment foundation (`run_m1a`) | ~0.5 min | Full pinned inputs |
| Lifecycle (`run_m1b`) | ~9 min | Full population reconstruction |
| Landmarks (`run_m1c`) | minutes-scale | Depends on hardware |
| Survival tables + KM (`run_m3a`) | ~1 min | |
| Corrected survival models (`run_m3_corrected`) | ~20 min | Verified end-to-end from earlier survival inputs |
| Monetary development fits (`run_m4_*`) | tens of minutes to hours | Depends on stage and hardware |
| Final refit / held-out inference / evaluation (`run_m5_*`) | hours-scale when executed fully | Requires prior interim artifacts |
| Peak memory | Multi-GB | Sparse designs; 16 GB class machines used in development |

Storage: several GB for interim Parquet/DuckDB under `data/interim/` plus ~2 GB class raw extracts.

## C. Dataset acquisition

1. Create or sign in to a [Kaggle](https://www.kaggle.com/) account.
2. Open the [WSDM – KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) and accept the competition rules.
3. Install the Kaggle CLI and place API credentials in `~/.kaggle/kaggle.json` (**never commit credentials**).
4. Download only the transaction and membership archives into `data/raw/kkbox/` (do **not** download user listening logs for this study):

```bash
mkdir -p data/raw/kkbox
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions_v2.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f members_v3.csv.7z
# Extract archives into data/raw/kkbox/ (e.g. 7z x file.7z -odata/raw/kkbox)
```

Expected uncompressed files:

- `transactions.csv`
- `transactions_v2.csv`
- `members_v3.csv`

The dataset remains subject to its original usage restrictions and is not covered by any software license of this repository. Do not redistribute Competition Data.

## D. Environment setup

```bash
uv sync --extra dev
```

Optional: set `MPLCONFIGDIR` to a writable directory if matplotlib cache warnings appear in restricted environments.

## E. Foundational data construction

Run stages in order. Each step depends on interim outputs of the previous steps.

```bash
# 1. Analytical payment foundation + registration-aligned population
uv run python scripts/run_m1a.py

# 2. Subscription lifecycle reconstruction
uv run python scripts/run_m1b.py

# 3. Point-in-time landmark datasets (includes survival-boundary rules)
uv run python scripts/run_m1c.py
```

## F. Survival modeling (corrected estimator)

```bash
# Survival customer table + train-only Kaplan–Meier baselines
uv run python scripts/run_m3a.py

# Corrected discrete-time survival models + development evaluation
uv run python scripts/run_m3_corrected.py
```

Primary aggregate outputs from the corrected survival stage are written under `artifacts/m3_corrected/` (gitignored by default). Fitted objects and customer-level predictions remain under `data/interim/` (local, unpublished).

## G. Monetary modeling (development)

Development monetary stages build targets, baselines, direct and two-part models, structured renewal, survival-conditioned predictors, and integrated validation evaluation. Entry points (no CLI flags beyond the script itself unless noted in the script docstring):

```bash
uv run python scripts/run_m4a.py      # monetary targets / renewal diagnostics
uv run python scripts/run_m4_c1.py    # baselines, Ridge, direct gradient boosting
uv run python scripts/run_m4_c2.py    # two-part models and focused diagnostics
uv run python scripts/run_m4_d1.py    # structured H150 renewal
uv run python scripts/run_m4_d2.py    # survival-conditioned monetary models
uv run python scripts/run_m4_e.py     # integrated development monetary evaluation
```

These stages write under `artifacts/m4*/` and `data/interim/m4*/` (gitignored). They support the development comparisons reported alongside held-out results; they do not replace the final held-out evaluation.

## H. Final refit, outcome-blind inference, freeze, and held-out evaluation

The completed experimental path after development selection:

```bash
# Final pooled refit on development acquisitions (frozen hyperparameters)
uv run python scripts/run_m5_a.py

# Outcome-blind held-out inference + prediction freeze
uv run python scripts/run_m5_b.py

# Preflight (no held-out outcomes), then evaluation / reporting
uv run python scripts/run_m5_c.py --stage preflight
uv run python scripts/run_m5_c.py --stage evaluate
uv run python scripts/run_m5_c.py --stage report

# Optional post-hoc diagnostics on accepted held-out frames
uv run python scripts/run_m5_d1.py --stage diagnostics
uv run python scripts/run_m5_d1.py --stage report
```

Notes:

- `run_m5_c.py --stage preflight` must not read held-out outcomes.
- Engineering smoke runs may use `--smoke-n-boot N` (isolated smoke output directory); the reported scientific evaluation used **10,000** bootstrap replicates under the frozen specification.
- If a prediction freeze lock is already present, do **not** instruct a routine reproduction to delete it. Re-running inference after a freeze is a deliberate integrity-sensitive action.
- Held-out outcomes were accessed for preflight-gated evaluation (and any documented smoke path) after specification and prediction freezing; see the [evaluation protocol](methodology/evaluation_protocol.md).

Aggregate outputs land under `artifacts/m5/` (gitignored). Customer-level prediction frames remain local.

## I. Descriptive cohort analysis (optional)

```bash
uv run python scripts/run_m1a.py   # if not already run
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py
uv run python scripts/run_m2.py
```

This path supports descriptive research figures under `artifacts/m2/`. It is **not** required to train survival or monetary models.

## J. Optional historical survival experiments

The following reproduce **historical** SAGA-era survival modeling. They are **not** required for current scientific results.

```bash
uv run python scripts/run_m3a.py   # prerequisite
uv run python scripts/run_m3b.py
uv run python scripts/run_m3c.py
uv run python scripts/run_m3_numerical_review.py
```

After corrected outputs exist, optional key-aligned comparison:

```bash
uv run python scripts/run_m3_corrected.py --compare-historical-only
# or
uv run python scripts/run_m3_corrected.py --compare-historical
```

## K. Testing

```bash
uv run pytest -q
```

Many tests use synthetic fixtures under `tests/fixtures/` and do **not** require licensed KKBox files. Full-data integration behavior is exercised by the pipeline scripts above when local data are present.

## L. Outputs and exclusions

| Location | Contents | Git |
|---|---|---|
| `artifacts/<stage>/` | Aggregate JSON/CSV and figures | Ignored by default; allowlist only after review |
| `artifacts/<stage>/private/` | Logs and restricted diagnostic samples | Ignored |
| `data/raw/` | Licensed source extracts | Ignored |
| `data/interim/` | DuckDB, Parquet, `.npy`, `.joblib` | Ignored |
| `dbt/target/`, `dbt/logs/` | Build outputs | Ignored |

Pipeline stages are sequential: later scripts read interim tables produced earlier. Customer-level predictions and fitted models must remain local.

## M. Reproducibility status

| Claim | Status |
|---|---|
| Corrected survival pipeline runs from survival-table inputs without historical SAGA artifacts | **Verified** (isolated real-data execution) |
| Development monetary stages and final held-out evaluation completed in this project workspace | **Completed** locally; authoritative aggregates under `artifacts/m5/` |
| Prediction freeze digests match the evaluated held-out frames | **Verified** in the completed evaluation preflight/integrity checks |
| Automated unit/contract test suite | **Passing** in development (`pytest`) |
| Full clean-clone reproduction by an external machine (download → all stages → matching digests) | **Not claimed** as independently re-run during documentation preparation |
| Public figure pack for held-out monetary and updated survival graphics | **Deferred** to a later figure-generation stage |

Current scientific claims for held-out monetary and survival performance are those of the completed final evaluation. Development validation metrics remain useful for selection history and comparison, and are labeled as such in the research chapters.
