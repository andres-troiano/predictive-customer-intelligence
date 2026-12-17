# Reproducing the Analysis

This guide covers environment setup, licensed data acquisition, automated tests, and the scientific pipeline entry points that support the published results. Method definitions appear in the [methodology chapters](methodology/data_and_population.md). Aggregate findings are summarized in the [research chapters](research/customer_value_results.md).

## Scope

The original scientific evaluation was completed in this project. The published repository includes source code, frozen configurations, tests, documentation, and figures.

Installation and data-independent automated tests were verified in an isolated release candidate (**332 passed**, **14 skipped**, no failures after data-dependent skips). The original evaluation used Python 3.11.14; that isolated install/test environment used Python 3.14.2.

Prediction freezes use historical digest safeguards. Under the current configuration, a newly generated independent freeze will not satisfy the archived expected-digest gate. Full independent end-to-end reproduction has not been verified. Do not bypass freeze locks or integrity checks.

## Repository contents

| Included after cloning | Not redistributed (local / licensed / gitignored) |
|---|---|
| Source code, configs, tests, public documentation | Licensed KKBox Competition Data under `data/raw/` |
| Public PNG/SVG figures under `docs/figures/` | Interim DuckDB/Parquet, fitted models, customer-level predictions |
| Locked dependencies in `uv.lock` | Aggregate evaluation JSON under most of `artifacts/` |
| Placeholder `.gitkeep` trees under `artifacts/` | Private local notes under `docs/local/` |
| | Curated chart JSON `artifacts/public_figures/figure_data.json` |

## Requirements

| Requirement | Detail |
|---|---|
| Python | ≥ 3.11 |
| Environment manager | [`uv`](https://docs.astral.sh/uv/) |
| Libraries | Declared in `pyproject.toml` / locked in `uv.lock` |
| Dev tests | `pytest` via `uv sync --extra dev` |

**Approximate wall times on the original development machine (hardware-dependent):**

| Stage | Approximate wall time |
|---|---|
| Payment foundation (`run_m1a`) | ~0.5 min |
| Lifecycle (`run_m1b`) | ~9 min |
| Landmarks (`run_m1c`) | minutes-scale |
| Survival tables + KM (`run_m3a`) | ~1 min |
| Corrected survival models (`run_m3_corrected`) | ~20 min |
| Monetary development fits (`run_m4_*`) | tens of minutes to hours |
| Final pooled refit (`run_m5_a`) | ~1,113 s |
| Held-out inference (`run_m5_b`) | ~31 s |
| Evaluation preflight (`run_m5_c --stage preflight`) | ~21 s |
| Full held-out evaluation (`run_m5_c --stage evaluate`) | ~143 s |

The measured final refit, inference, preflight, and evaluation stages sum to about **22 minutes** on that machine, excluding upstream workflows and optional diagnostics. Peak memory is multi-GB; storage needs several GB under `data/interim/` plus roughly 2 GB for raw extracts.

## Dataset acquisition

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

Expected uncompressed files: `transactions.csv`, `transactions_v2.csv`, `members_v3.csv`.

Competition Data remain under their original usage restrictions and are not covered by any software license of this repository. Do not redistribute them.

## Environment and tests

```bash
uv sync --extra dev
uv lock --check    # optional; does not rewrite uv.lock
uv run pytest -q
```

Most tests use synthetic fixtures under `tests/fixtures/` and do not require licensed files. On a clean checkout without raw data or archived scientific artifacts, those data-dependent checks **skip** with an explicit reason. When local data or artifacts are present, the same tests continue to assert against them.

In the isolated release candidate (no raw data, no scientific artifacts): **332 passed**, **14 skipped**, no failures.

Optional: set `MPLCONFIGDIR` to a writable directory if matplotlib cache warnings appear in restricted environments.

## Scientific pipeline entry points

Script names retain internal stage identifiers as executable entry points. Stages are sequential: later scripts read interim outputs from earlier ones. Rebuilding published aggregates requires licensed data and the full upstream chain; the command sequence below is **not** claimed as immediately executable from a bare clone without that work.

### Data construction

```bash
uv run python scripts/run_m1a.py
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py
```

### Survival (corrected estimator)

Canonical results use the corrected L-BFGS-B discrete-time logistic hazard path—not the historical SAGA experiments.

```bash
uv run python scripts/run_m3a.py
uv run python scripts/run_m3_corrected.py
```

### Monetary development

```bash
uv run python scripts/run_m4a.py
uv run python scripts/run_m4_c1.py
uv run python scripts/run_m4_c2.py
uv run python scripts/run_m4_d1.py
uv run python scripts/run_m4_d2.py
uv run python scripts/run_m4_e.py
```

These stages support development selection; they do not replace the final held-out evaluation.

### Final refit, freeze, and held-out evaluation

**Important.** Evaluation configuration records an archived expected prediction-freeze digest. A newly created freeze will not match that digest, so outcome-gated evaluation will refuse access under the current configuration. Do not delete or bypass `FREEZE_COMPLETE.lock` to force a match. Full independent end-to-end reproduction has not been verified.

```bash
uv run python scripts/run_m5_a.py
uv run python scripts/run_m5_b.py
uv run python scripts/run_m5_c.py --stage preflight
uv run python scripts/run_m5_c.py --stage evaluate
uv run python scripts/run_m5_c.py --stage report
# Optional post-hoc diagnostics
uv run python scripts/run_m5_d1.py --stage diagnostics
uv run python scripts/run_m5_d1.py --stage report
```

- `run_m5_c.py --stage preflight` must not read held-out outcomes.
- The reported scientific evaluation used **10,000** customer bootstraps. Engineering smoke paths may use `--smoke-n-boot N` with an isolated smoke output directory.

### Public figures

Published PNG/SVG files live under `docs/figures/`.

```bash
uv run python scripts/render_public_figures.py --help
uv run python scripts/render_public_figures.py --stage render   # from figure_data.json
uv run python scripts/render_public_figures.py --stage all      # export then render
```

| Layer | Location | Public? |
|---|---|---|
| Published images | `docs/figures/*.{png,svg}` | Yes |
| Renderer / exporter | `scripts/render_public_figures.py`, `src/.../public_figures/` | Yes |
| Synthetic test fixture | `tests/fixtures/public_figures_minimal.json` | Yes |
| Curated chart JSON | `artifacts/public_figures/figure_data.json` | No (gitignored) |
| Upstream aggregates | `artifacts/m5/c/*.json`, `artifacts/m5/d1/*.json` | No (gitignored) |

Ordinary `uv sync` / `pytest` do not require the private chart JSON. Regenerating the published scientific figures requires curated aggregates from a completed evaluation.

### Optional workflows

Descriptive cohorts (`run_m2.py`) and historical SAGA survival (`run_m3b.py`, `run_m3c.py`, …) are not required for the current scientific results.

## Outputs and exclusions

| Location | Contents | Git |
|---|---|---|
| `artifacts/<stage>/` | Aggregate JSON/CSV and figures | Ignored by default; `.gitkeep` placeholders only |
| `artifacts/<stage>/private/` | Logs and restricted diagnostics | Ignored |
| `data/raw/` | Licensed source extracts | Ignored |
| `data/interim/` | DuckDB, Parquet, model objects | Ignored |
| `docs/local/` | Private local notes | Ignored |
| `dbt/target/`, `dbt/logs/` | Build outputs | Ignored |

## Reproducibility status

| Claim | Status |
|---|---|
| Fresh install from `uv.lock` and data-independent tests in an isolated release candidate | Verified (332 passed, 14 skipped) |
| Corrected survival path from survival-table inputs without historical SAGA artifacts | Verified earlier on real data in this project |
| Completed development monetary stages and final held-out evaluation | Completed; aggregates remain local under `artifacts/m5/` |
| Archived freeze files match recorded digests | Verified by read-only hashing (72/72 freeze inventory files) |
| Public figure renderer from synthetic fixtures | Verified (temporary output directory) |
| Full clean-clone reproduction matching historical digests | Not verified |
| Independent evaluation against a newly created freeze without configuration changes | Blocked by the archived expected-digest gate |

Published scientific claims are those of the completed final evaluation. Development validation metrics remain useful for selection history and are labeled as such in the research chapters.
