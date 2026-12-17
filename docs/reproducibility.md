# Reproducing the Analysis

This guide describes what an external reader can install, test, and (with independently obtained data) attempt to re-run. Methodological definitions appear in the [methodology chapters](methodology/data_and_population.md). Aggregate findings are summarized in the [research chapters](research/customer_value_results.md).

Executable script names retain internal stage identifiers as technical entry points; they are not a required reading order for the scientific narrative.

## A. What you get after cloning

| Included in a public clone | Not included (local / licensed / gitignored) |
|---|---|
| Source code, configs, tests, public documentation | Licensed KKBox Competition Data under `data/raw/` |
| Public PNG/SVG figures under `docs/figures/` | Interim DuckDB/Parquet, fitted models, customer-level predictions |
| Locked dependency file `uv.lock` | Aggregate evaluation JSON under `artifacts/m5/` (and most of `artifacts/`) |
| Placeholder `.gitkeep` trees under `artifacts/` | Private reports under `docs/local/` |
| | Curated chart-ready `artifacts/public_figures/figure_data.json` |

Published chapters cite held-out aggregates from a completed evaluation. Rebuilding those aggregates requires licensed data and a long sequential pipeline (below). **Byte-identical recreation of the archived prediction-freeze digest is not claimed.**

## B. Two verification modes (do not confuse them)

| Mode | Intent | What matches |
|---|---|---|
| **Archived-experiment verification** | Confirm that preserved local freeze files still match owner-recorded digests | Exact SHA-256 of historical M5.B/C artifacts |
| **Independent reproduction** | Re-run the frozen *procedure* on freshly obtained data in an empty workspace | Scientific protocol and safeguards; new freeze digests will differ |

The evaluation config currently embeds an **owner-expected** M5.B manifest digest used as an outcome-access gate for archived verification. An independent new freeze will not match that historical digest by design. Do not delete or bypass an existing `FREEZE_COMPLETE.lock` to “force” a match.

## C. Requirements

| Requirement | Detail |
|---|---|
| Python | ≥ 3.11 (isolated release-candidate tests used CPython 3.14 via `uv`) |
| Environment manager | [`uv`](https://docs.astral.sh/uv/) |
| Core libraries | Declared in `pyproject.toml` / locked in `uv.lock` |
| Dev tests | `pytest` via `uv sync --extra dev` |
| OS | Developed on macOS; other Unix-like systems expected to work with the same Python stack |

**Resources (approximate, development machine; not a universal guarantee):**

| Stage | Approximate wall time | Notes |
|---|---|---|
| Payment foundation (`run_m1a`) | ~0.5 min | Full pinned inputs |
| Lifecycle (`run_m1b`) | ~9 min | Full population reconstruction |
| Landmarks (`run_m1c`) | minutes-scale | Depends on hardware |
| Survival tables + KM (`run_m3a`) | ~1 min | |
| Corrected survival models (`run_m3_corrected`) | ~20 min | Verified end-to-end from earlier survival inputs in this project |
| Monetary development fits (`run_m4_*`) | tens of minutes to hours | Depends on stage and hardware |
| Final refit / held-out inference / evaluation (`run_m5_*`) | hours-scale when executed fully | 10,000 bootstrap replicates in the reported evaluation |
| Peak memory | Multi-GB | Sparse designs; 16 GB class machines used in development |

Storage: several GB for interim Parquet/DuckDB under `data/interim/` plus ~2 GB class raw extracts.

## D. Dataset acquisition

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

The dataset remains subject to its original usage restrictions and is not covered by any software license of this repository. Do not redistribute Competition Data.

## E. Environment setup

```bash
uv sync --extra dev
# Optional lock verification (does not rewrite uv.lock):
uv lock --check
```

Optional: set `MPLCONFIGDIR` to a writable directory if matplotlib cache warnings appear in restricted environments.

## F. Automated tests without KKBox data

```bash
uv run pytest -q
```

Most tests use synthetic fixtures under `tests/fixtures/` and do **not** require licensed files. On a clean public checkout, tests that need raw extracts or historical scientific artifacts **skip** with an explicit reason rather than failing. Tests that *do* see local data/artifacts continue to assert against them.

**Verified (isolated release-candidate environment, no raw data / no scientific artifacts):** installation from `uv.lock`, package imports resolving inside the candidate, and the automated suite green with skips for data-dependent checks. See the private M5.D3 audit report for counts and platform details.

## G. Foundational data construction

```bash
uv run python scripts/run_m1a.py
uv run python scripts/run_m1b.py
uv run python scripts/run_m1c.py
```

## H. Survival modeling (corrected estimator)

Canonical results use the corrected L-BFGS-B discrete-time logistic hazard path—not the historical SAGA experiments.

```bash
uv run python scripts/run_m3a.py
uv run python scripts/run_m3_corrected.py
```

Primary aggregate outputs land under `artifacts/m3_corrected/` (gitignored). Fitted objects and customer-level predictions remain under `data/interim/` (local).

## I. Monetary modeling (development)

```bash
uv run python scripts/run_m4a.py
uv run python scripts/run_m4_c1.py
uv run python scripts/run_m4_c2.py
uv run python scripts/run_m4_d1.py
uv run python scripts/run_m4_d2.py
uv run python scripts/run_m4_e.py
```

These stages write under `artifacts/m4*/` and `data/interim/m4*/` (gitignored). They support development selection; they do not replace the final held-out evaluation.

## J. Final refit, outcome-blind inference, freeze, and held-out evaluation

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

Notes:

- `run_m5_c.py --stage preflight` must not read held-out outcomes.
- The reported scientific evaluation used **10,000** customer bootstraps. Engineering smoke paths may use `--smoke-n-boot N` with an isolated smoke output directory.
- If `FREEZE_COMPLETE.lock` is already present, do **not** overwrite it for routine reproduction.
- **Independent reproduction caveat (static):** `configs/m5_c.json` records `owner_expected_manifest_sha256` for the archived freeze. A newly created M5.B freeze will have a different digest; outcome-gated evaluation against the historical expected hash will refuse access until an explicit independent-reproduction workflow is designed (without weakening freeze locks). That workflow was **not** implemented in this stage.

Aggregate outputs land under `artifacts/m5/` (gitignored). Customer-level prediction frames remain local.

## K. Public figures

Published PNG/SVG files live under `docs/figures/` and are version-controlled.

```bash
# Renderer + exporter (requires local curated aggregates or prior M5.C/D1 JSON)
uv run python scripts/render_public_figures.py --help
uv run python scripts/render_public_figures.py --stage render   # from figure_data.json
uv run python scripts/render_public_figures.py --stage all      # export then render
```

| Layer | Location | Public? |
|---|---|---|
| Published images | `docs/figures/*.{png,svg}` | Yes |
| Renderer / exporter | `scripts/render_public_figures.py`, `src/customer_intelligence/public_figures/` | Yes |
| Synthetic test fixture | `tests/fixtures/public_figures_minimal.json` | Yes |
| Curated chart JSON | `artifacts/public_figures/figure_data.json` | No (gitignored) |
| Upstream aggregates | `artifacts/m5/c/*.json`, `artifacts/m5/d1/*.json` | No (gitignored) |

Ordinary `uv sync` / `pytest` do **not** require the private `figure_data.json`. Reproducing the *published scientific* figures requires regenerating or possessing the curated aggregates from a completed evaluation—not claimed for a bare clone.

## L. Optional / historical workflows

Descriptive cohorts (`run_m2.py`) and historical SAGA survival (`run_m3b.py`, `run_m3c.py`, …) are **not** required for the current scientific results. See script docstrings before use.

## M. Outputs and exclusions

| Location | Contents | Git |
|---|---|---|
| `artifacts/<stage>/` | Aggregate JSON/CSV and figures | Ignored by default; `.gitkeep` placeholders only |
| `artifacts/<stage>/private/` | Logs and restricted diagnostics | Ignored |
| `data/raw/` | Licensed source extracts | Ignored |
| `data/interim/` | DuckDB, Parquet, `.npy`, `.joblib` | Ignored |
| `docs/local/` | Owner-private milestone reports | Ignored |
| `dbt/target/`, `dbt/logs/` | Build outputs | Ignored |

## N. Reproducibility status

| Claim | Status |
|---|---|
| Fresh `uv sync --extra dev` from `uv.lock` in an isolated candidate | **Verified** (M5.D3 isolated candidate) |
| Automated tests without KKBox data / without scientific artifacts | **Verified** (pass with explicit skips) |
| Corrected survival pipeline from survival-table inputs without historical SAGA artifacts | **Verified** earlier in this project (real-data execution) |
| Development monetary stages and final held-out evaluation in the owner workspace | **Completed** locally; authoritative aggregates under `artifacts/m5/` |
| Archived freeze digests match preserved prediction files | **Verified** by read-only hashing in M5.D3 (72/72 freeze inventory files) |
| Public figure renderer from synthetic fixtures | **Verified** (temporary output directory) |
| Full clean-clone experimental reproduction to matching historical digests | **Not claimed**; independent full reproduction **not executed** in M5.D3 |
| Independent M5.C evaluation against a newly created freeze without config changes | **Blocked** by design of the archived owner-expected digest gate (static finding) |

Current scientific claims for held-out monetary and survival performance are those of the completed final evaluation. Development validation metrics remain useful for selection history and are labeled as such in the research chapters.
