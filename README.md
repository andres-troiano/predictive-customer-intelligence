# Predictive Customer Intelligence

Survival analysis, retention, and restricted-horizon customer lifetime value modeling for subscription customers.

**Status:** M3 corrected optimization complete; awaiting owner review before M3 close / M4.  
**Design:** [`docs/project_design.md`](docs/project_design.md)  
**Evaluation protocol:** [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md)  
**M0 protocol:** [`docs/m0_dataset_feasibility.md`](docs/m0_dataset_feasibility.md)  
**M0 report:** [`docs/milestone_reports/m0_report.md`](docs/milestone_reports/m0_report.md)  
**M0 targeted review:** [`docs/milestone_reports/m0_targeted_review.md`](docs/milestone_reports/m0_targeted_review.md)  
**M1.A report:** [`docs/milestone_reports/m1a_report.md`](docs/milestone_reports/m1a_report.md)  
**M1.B report:** [`docs/milestone_reports/m1b_report.md`](docs/milestone_reports/m1b_report.md)  
**M1.B targeted review:** [`docs/milestone_reports/m1b_targeted_review.md`](docs/milestone_reports/m1b_targeted_review.md)  
**M1.C report:** [`docs/milestone_reports/m1c_report.md`](docs/milestone_reports/m1c_report.md)  
**M1 closure note:** [`docs/milestone_reports/m1_closure_note.md`](docs/milestone_reports/m1_closure_note.md)  
**M2 report:** [`docs/milestone_reports/m2_report.md`](docs/milestone_reports/m2_report.md)  
**M3.A report:** [`docs/milestone_reports/m3a_report.md`](docs/milestone_reports/m3a_report.md)  
**M3.B report:** [`docs/milestone_reports/m3b_report.md`](docs/milestone_reports/m3b_report.md)  
**M3.C report:** [`docs/milestone_reports/m3c_report.md`](docs/milestone_reports/m3c_report.md)  
**M3 numerical review:** [`docs/milestone_reports/m3_numerical_review.md`](docs/milestone_reports/m3_numerical_review.md)  
**M3 corrected report:** [`docs/milestone_reports/m3_corrected_report.md`](docs/milestone_reports/m3_corrected_report.md)

## Dataset and Usage Policy

This project is an independent educational and methodological research initiative focused on customer intelligence, survival analysis, and customer lifetime value modeling.

It uses the [WSDM – KKBox's Churn Prediction Challenge dataset](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data), subject to the original [competition rules](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules).

The dataset remains subject to its original usage restrictions and is not covered by the software license of this repository.

This repository publishes only source code, methodological documentation, and non-identifying aggregate research findings. Original data, customer-level records, identifiers, processed datasets, and individual predictions are not redistributed.

To reproduce the experiments, users must obtain the dataset independently through Kaggle and accept the applicable competition rules.

This project is not affiliated with or endorsed by KKBox or Kaggle.

## Current milestone

M3 corrected numerical optimization and experimental reproduction is complete (validation only; historical M3.B/C/numerical-review artifacts preserved; held-out reserved). See [`docs/milestone_reports/m3_corrected_report.md`](docs/milestone_reports/m3_corrected_report.md). Upstream contracts: [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md), [`docs/milestone_reports/m3a_report.md`](docs/milestone_reports/m3a_report.md), [`docs/milestone_reports/m3b_report.md`](docs/milestone_reports/m3b_report.md), [`docs/milestone_reports/m3c_report.md`](docs/milestone_reports/m3c_report.md).

Empirical diagnostics require locally available competition files obtained under accepted Kaggle rules. Raw data are not redistributed by this repository.

## Environment

Requires Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

## Reproduce M3 corrected

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m3a.py   # prerequisite
# Optional historical comparisons: existing artifacts/m3b and data/interim/m3b
uv run python scripts/run_m3_corrected.py
```

Writes aggregates and figures under `artifacts/m3_corrected/` and corrected models / validation survival predictions under `data/interim/m3_corrected/` (local; unpublished). Does not overwrite original M3.B/C artifacts.

## Reproduce M3.C

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m3a.py   # prerequisite
uv run python scripts/run_m3b.py   # prerequisite
uv run python scripts/run_m3c.py
```

Writes aggregate evaluation tables and figures under `artifacts/m3c/` (uses frozen M3.B predictions; does not retrain).

## Reproduce M3.B

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m3a.py   # prerequisite
uv run python scripts/run_m3b.py
```

Writes aggregates and figures under `artifacts/m3b/` and fitted models / validation survival predictions under `data/interim/m3b/` (local; unpublished).

## Reproduce M3.A

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m3a.py
```

Writes aggregates under `artifacts/m3a/` and customer-level training/prediction tables under `data/interim/m3a/` (local; unpublished).

## Reproduce M2

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py   # prerequisite
uv run python scripts/run_m2.py
```

Writes aggregate tables and figures under `artifacts/m2/` (git-ignored by default) and a local DuckDB under `data/interim/m2/` (unpublished).

## Data acquisition

1. Create or sign in to a [Kaggle](https://www.kaggle.com/) account.
2. Open [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) and **accept the competition rules**.
3. Install the Kaggle CLI and place API credentials in `~/.kaggle/kaggle.json` (never commit credentials).
4. Download only the transaction and membership archives into `data/raw/kkbox/` (do **not** download user listening logs for V1):

```bash
mkdir -p data/raw/kkbox
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f transactions_v2.csv.7z
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox -f members_v3.csv.7z
# Extract .7z archives into data/raw/kkbox/ (e.g. 7z x file.7z -odata/raw/kkbox)
```

Expected uncompressed files after extraction:

- `transactions.csv` — transactions through 2017-02-28 (documented)
- `transactions_v2.csv` — additional/refreshed transactions through 2017-03-31 (documented; do not concatenate blindly)
- `members_v3.csv` — membership attributes without `expiration_date`

## Reproduce M1.C

```bash
uv run python scripts/run_m1a.py   # prerequisite
uv run python scripts/run_m1b.py   # prerequisite
uv run python scripts/run_m1c.py
```

Writes landmark tables under `data/interim/m1c/` (git-ignored) and aggregate diagnostics under `artifacts/m1c/`.

## Reproduce M1.B

```bash
uv run python scripts/run_m1a.py   # prerequisite analytical foundation
uv run python scripts/run_m1b.py
```

Writes lifecycle tables under `data/interim/m1b/` (git-ignored) and aggregate diagnostics under `artifacts/m1b/`.

## Reproduce M1.A

```bash
uv run python scripts/run_m1a.py
```

Writes interim Parquet and DuckDB under `data/interim/m1a/` (git-ignored) and aggregate diagnostics under `artifacts/m1a/`. dbt project: `dbt/`.

## Reproduce M0 audit

```bash
uv run python scripts/run_m0_audit.py
```

Artifacts write to `artifacts/m0/`. Customer-level traces and other potentially restricted outputs go under `artifacts/m0/private/` (git-ignored). The consolidated report is [`docs/milestone_reports/m0_report.md`](docs/milestone_reports/m0_report.md).

## Tests

```bash
uv run pytest -q
```

## Scope notes

- Do not commit or push raw data, credentials, DuckDB files, customer-level outputs, or unreviewed generated artifacts.
- Generated files under `artifacts/` remain git-ignored by default; allowlist only after content review.
- Proceed to later milestones only with owner approval of the relevant stage.
