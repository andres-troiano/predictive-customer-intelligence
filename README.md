# Predictive Customer Intelligence

Survival analysis, retention, and restricted-horizon customer lifetime value modeling for subscription customers.

**Status:** M0 — Dataset Feasibility complete; recommendation `conditional go` pending owner review.  
**Design:** [`docs/project_design.md`](docs/project_design.md)  
**M0 protocol:** [`docs/m0_dataset_feasibility.md`](docs/m0_dataset_feasibility.md)  
**M0 report:** [`docs/milestone_reports/m0_report.md`](docs/milestone_reports/m0_report.md)

## Current milestone

M0 audits whether the KKBox Churn Prediction Challenge transactions and membership files can support the provisional V1 design (early prediction at days 30/60, ~180-day payment horizon, chronological evaluation).

Empirical diagnostics require locally available competition files obtained under accepted Kaggle rules. Raw data are not redistributed by this repository.

## Environment

Requires Python ≥ 3.11 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

## Data acquisition (owner action)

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

- Do not commit or push data, credentials, DuckDB files, or restricted artifacts.
- Do not start M1 without an owner-reviewed M0 go/no-go decision.
