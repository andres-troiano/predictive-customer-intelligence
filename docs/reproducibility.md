# Reproducing the Analysis

This guide describes how to reproduce the project’s analytical foundation and corrected survival-modeling pipeline from a clean clone, assuming legitimate access to the KKBox competition dataset. Methodological definitions appear in the [methodology chapters](methodology/data_and_population.md).

Executable script and package names retain internal stage identifiers where they are part of the repository layout; they are technical entry points, not a required reading order for the scientific narrative.

## A. Requirements

| Requirement | Detail |
|---|---|
| Python | ≥ 3.11 |
| Environment manager | [`uv`](https://docs.astral.sh/uv/) |
| Core libraries | Declared in `pyproject.toml` / locked in `uv.lock` (DuckDB, pandas, NumPy, SciPy, scikit-learn, matplotlib, dbt-duckdb, …) |
| Dev tests | `pytest` via `uv sync --extra dev` |
| OS | Developed on macOS; other Unix-like systems expected to work with the same Python stack |

**Resources (measured on the development machine used for this project; not a universal guarantee):**

| Stage | Approximate wall time | Notes |
|---|---|---|
| Payment foundation (`run_m1a`) | ~0.5 min | Full pinned inputs |
| Lifecycle (`run_m1b`) | ~9 min | Full population reconstruction |
| Landmarks (`run_m1c`) | minutes-scale | Depends on hardware |
| Survival tables + KM (`run_m3a`) | ~1 min | |
| Corrected survival models (`run_m3_corrected`) | ~20 min | Verified end-to-end from M3.A inputs |
| Peak memory | Multi-GB | Sparse designs; 16 GB class machines used in development |

Storage: several GB for interim Parquet/DuckDB under `data/interim/` plus ~2 GB class raw extracts.

## B. Dataset acquisition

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

## C. Environment setup

```bash
uv sync --extra dev
```

Optional: set `MPLCONFIGDIR` to a writable directory if matplotlib cache warnings appear in restricted environments.

## D. Primary execution path

Run stages in order. Each step depends on interim outputs of the previous steps.

```bash
# 1. Analytical payment foundation + registration-aligned population
uv run python scripts/run_m1a.py

# 2. Subscription lifecycle reconstruction
uv run python scripts/run_m1b.py

# 3. Point-in-time landmark datasets (includes survival-boundary rules)
uv run python scripts/run_m1c.py

# 4. Survival customer table + train-only Kaplan–Meier baselines
uv run python scripts/run_m3a.py

# 5. Corrected discrete-time survival models + evaluation
uv run python scripts/run_m3_corrected.py
```

Step 5 depends on M3.A outputs (and M1.C structured-comparator flags). It does **not** require original SAGA model artifacts, M3.C outputs, or numerical-review aggregates.

Primary aggregate outputs from step 5 are written under `artifacts/m3_corrected/` (gitignored by default). Fitted objects and customer-level validation predictions are written under `data/interim/m3_corrected/` (local, unpublished).

## E. Descriptive cohort analysis (optional)

Cohort, retention, and historical monetary baseline analysis:

```bash
uv run python scripts/run_m1a.py   # if not already run
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py
uv run python scripts/run_m2.py
```

This path supports descriptive research figures under `artifacts/m2/`. It is **not** required to train or evaluate the corrected survival models.

## F. Optional historical experiments

The following reproduce **historical** SAGA-era modeling and evaluation. They are **not** required for current scientific results.

```bash
uv run python scripts/run_m3a.py   # prerequisite
uv run python scripts/run_m3b.py   # historical SAGA grid
uv run python scripts/run_m3c.py   # evaluation of historical SAGA predictions
uv run python scripts/run_m3_numerical_review.py
```

After corrected outputs exist, optional key-aligned comparison against historical SAGA predictions:

```bash
uv run python scripts/run_m3_corrected.py --compare-historical-only
```

Or fit the corrected grid and compare in one invocation (still writes corrected outputs first):

```bash
uv run python scripts/run_m3_corrected.py --compare-historical
```

`--compare-historical-only` requires historical files such as:

- `artifacts/m3b/primary_results.json`
- `data/interim/m3b/val_predictions_summary_L{30,60}_{temporal,full}.parquet`
- `data/interim/m3b/val_survival_L{30,60}_{temporal,full}.npy`

If those files are missing, the command exits with a clear error and does not imply failure of the corrected pipeline.

## G. Testing

```bash
uv run pytest -q
```

Many tests use synthetic fixtures under `tests/fixtures/` and do **not** require licensed KKBox files. Full-data integration behavior is exercised by the pipeline scripts above when local data are present.

## H. Outputs and exclusions

| Location | Contents | Git |
|---|---|---|
| `artifacts/<stage>/` | Aggregate JSON/CSV and figures | Ignored by default; allowlist only after review |
| `artifacts/<stage>/private/` | Logs and restricted diagnostic samples | Ignored |
| `data/raw/` | Licensed source extracts | Ignored |
| `data/interim/` | DuckDB, Parquet, `.npy`, `.joblib` | Ignored |
| `dbt/target/`, `dbt/logs/` | Build outputs | Ignored |

Pipeline stages are sequential: later scripts read interim tables produced earlier. Customer-level predictions and fitted models must remain local.

## I. Reproducibility status

| Claim | Status |
|---|---|
| Corrected pipeline runs from M3.A inputs without historical SAGA artifacts | **Verified** (isolated real-data execution) |
| Selected regularization strengths and primary validation metrics match the approved corrected experiment within tight numerical tolerance | **Verified** in that isolation test |
| Optional historical comparison CLI behavior | **Verified** against the current entry point |
| Automated unit/contract test suite | **Passing** in development (`pytest`) |
| Full clean-clone reproduction by an external machine (download → all stages) | **Not claimed** as independently re-run during documentation preparation |
| Held-out final evaluation | **Not yet executed** (reserved) |

Current scientific survival results are those of the corrected L-BFGS experiment. Historical SAGA metrics are superseded for current use and should be cited only as historical context.
