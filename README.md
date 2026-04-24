# Sentiment

Pipeline for extracting and analyzing sentiment from SEC 10-K filings.

The project builds a point-in-time universe of U.S. non-financial 10-K filers, downloads annual filings from EDGAR, extracts target sections, computes text features, and renders simple diagnostic plots.

Current feature sets:

- Loughran-McDonald sentiment features
- Readability features
- Year-over-year section change features

Current extracted sections:

- `Item_1A` - Risk Factors
- `Item_7` - MD&A
- `Item_7A` - Quantitative and Qualitative Disclosures About Market Risk

## Why this exists

The main goal is to create a reproducible research dataset for questions like:

- How negative are Risk Factors versus MD&A?
- How does disclosure language change over time?
- Which sections are most boilerplate versus most dynamic year to year?
- Do changes in filing tone or language predict later outcomes?

## Repo Layout

```text
config/      Pipeline configuration
docs/        Methodology / writeup material
notebooks/   Scratch analysis
src/
  common/    Config, SEC client, metadata store
  ingest/    Universe build + filing download
  parse/     HTML cleaning + section extraction + validation
  features/  LM, readability, YoY change features
  analysis/  Plots and aggregations
tests/       Focused regression tests
run.ps1      Windows pipeline runner
```

Generated artifacts are written under `data/` and are ignored by git.

## Setup

### 1. Create a virtual environment

Use a real local Python install, not the Windows Store alias.

Recommended on this machine:

```powershell
C:\Users\Eric\AppData\Local\Programs\Python\Python313\python.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Set the SEC user agent

SEC EDGAR requires a descriptive user agent:

```powershell
$env:SEC_USER_AGENT = "Your Name your.email@example.com"
```

### 3. Add the LM dictionary

`features` expects the Loughran-McDonald master dictionary at:

`data/dictionaries/LoughranMcDonald_MasterDictionary.csv`

This file is intentionally not committed.

## Running the pipeline

The project uses [`run.ps1`](C:/Users/Eric/OneDrive/Desktop/Personal%20Projects/Sentiment/run.ps1) as the main entrypoint.

```powershell
.\run.ps1 help
```

Stages:

```powershell
.\run.ps1 check
.\run.ps1 universe
.\run.ps1 ingest
.\run.ps1 parse
.\run.ps1 validate
.\run.ps1 features
.\run.ps1 plots
```

Recommended full run:

```powershell
.\run.ps1 universe
.\run.ps1 ingest
.\run.ps1 parse
.\run.ps1 validate
.\run.ps1 features
.\run.ps1 plots
```

## What each stage does

### `universe`

- Fetches SEC ticker metadata
- Builds the study universe from configured form types and year bounds
- Excludes financials using SIC filters
- Writes:
  - `data/companies.parquet`
  - `data/candidate_filings.parquet`

### `ingest`

- Downloads primary filing documents for rows in `candidate_filings.parquet`
- Stores them under `data/raw/<cik>/<accession>/...`
- Records metadata in `data/metadata.db`

### `parse`

- Cleans filing HTML into regex-friendly text
- Extracts `Item_1A`, `Item_7`, and `Item_7A`
- Writes one parquet file per year under `data/parsed/year=*/sections.parquet`

### `validate`

- Reports parse quality
- Surfaces all-empty filings, missing-header cases, clustered headers, and end-marker failures
- Useful after parser/config changes

### `features`

- Computes:
  - LM dictionary sentiment
  - readability metrics
  - year-over-year section changes
- Writes parquet outputs under `data/features/`

### `plots`

- Renders high-level overview plots to `data/plots/`

## Configuration

Main config files:

- [`config/universe.yaml`](C:/Users/Eric/OneDrive/Desktop/Personal%20Projects/Sentiment/config/universe.yaml)
- [`config/sections.yaml`](C:/Users/Eric/OneDrive/Desktop/Personal%20Projects/Sentiment/config/sections.yaml)

Important defaults:

- filing window: `2015-2024`
- form types: `10-K`
- financials excluded by SIC

## Outputs

Typical generated outputs:

- `data/companies.parquet`
- `data/candidate_filings.parquet`
- `data/metadata.db`
- `data/parsed/year=*/sections.parquet`
- `data/features/lm.parquet`
- `data/features/readability.parquet`
- `data/features/yoy_changes.parquet`
- `data/plots/sentiment_over_time.png`
- `data/plots/tone_distribution.png`

## Tests

Current tests are focused and narrow:

- universe filtering respects configured form types
- parse input filtering respects the current candidate manifest

Run:

```powershell
pytest
```

## Known issues / caveats

- The parser still needs occasional regex tuning for older or unusually formatted annual reports.
- `validate` should be treated as part of the normal workflow after parser changes.
- A broken virtual environment created from the Windows Store `python.exe` alias can cause slow imports, hangs, or unusable executables.
- This folder may sit inside a larger parent git repository. If you want `Sentiment` to be its own GitHub repo, initialize or split git history accordingly.

## Next useful additions

- richer parser fixture tests
- validation artifacts written to CSV/parquet
- a joined modeling-ready dataset
- more analysis plots and section-level diagnostics
- downstream labels for predictive modeling
