"""Build the study universe.

Fetches SEC's ticker registry, then pulls each company's filing history
to identify 10-Ks filed within [start_year, end_year]. Excludes financials
by SIC code.

Outputs:
- data/companies.parquet        : one row per company (cik, ticker, name, sic)
- data/candidate_filings.parquet: one row per 10-K filing in the window
- populates `companies` table in data/metadata.db

This is a point-in-time build: a company appears in the universe if it
filed a 10-K during the window, regardless of whether it still exists today.
This avoids survivorship bias.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.common.config import DATA_DIR, UniverseConfig
from src.common.metadata import MetadataStore
from src.common.sec_client import SECClient

logger = logging.getLogger(__name__)


def fetch_company_tickers(client: SECClient, url: str) -> pd.DataFrame:
    """Fetch SEC's ticker -> CIK mapping. Returns a DataFrame with cik, ticker, name."""
    raw = client.get_json(url)
    # Shape is {"0": {"cik_str": ..., "ticker": ..., "title": ...}, "1": {...}, ...}
    rows = list(raw.values()) if isinstance(raw, dict) else raw
    df = pd.DataFrame(rows)
    df["cik"] = df["cik_str"].astype(int).astype(str).str.zfill(10)
    df = df.rename(columns={"title": "name"})
    return df[["cik", "ticker", "name"]].drop_duplicates(subset=["cik"])


def fetch_company_submissions(client: SECClient, cik: str) -> dict:
    """Fetch filing history for a single company."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    return client.get_json(url)


def extract_10k_filings(
    submissions: dict,
    start_year: int,
    end_year: int,
    form_types: list[str],
) -> pd.DataFrame:
    """Pull configured 10-K filing forms from a submissions payload."""
    recent = submissions.get("filings", {}).get("recent", {})
    if not recent:
        return pd.DataFrame()
    df = pd.DataFrame(recent)
    if df.empty:
        return df
    df = df[df["form"].isin(form_types)].copy()
    df["filing_date"] = pd.to_datetime(df["filingDate"])
    df["year"] = df["filing_date"].dt.year
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)]
    return df[["accessionNumber", "form", "filingDate", "reportDate",
               "primaryDocument", "primaryDocDescription"]].reset_index(drop=True)


def is_excluded_sic(sic: int | None, excluded_ranges: list[tuple[int, int]]) -> bool:
    if sic is None:
        return False
    return any(lo <= sic <= hi for lo, hi in excluded_ranges)


def build_universe(config: UniverseConfig, db: MetadataStore,
                   limit_companies: int | None = None) -> pd.DataFrame:
    """Build universe and persist to companies/filings tables.

    limit_companies: for dev/testing. None = all.
    Returns a DataFrame of candidate filings.
    """
    client = SECClient(config.user_agent, config.requests_per_second)

    logger.info("Fetching SEC ticker universe...")
    tickers = fetch_company_tickers(client, config.company_tickers_url)
    logger.info("Fetched %d ticker entries", len(tickers))

    if limit_companies:
        tickers = tickers.head(limit_companies)
        logger.warning("DEV MODE: limiting to first %d companies", limit_companies)

    all_filings: list[dict] = []
    companies_meta: list[dict] = []

    for i, row in enumerate(tickers.itertuples(index=False), 1):
        if i % 100 == 0:
            logger.info("Processed %d/%d companies", i, len(tickers))
        try:
            subs = fetch_company_submissions(client, row.cik)
        except Exception as e:
            logger.warning("Failed submissions for %s (%s): %s", row.cik, row.ticker, e)
            continue

        sic = subs.get("sic")
        sic_int = int(sic) if sic and str(sic).isdigit() else None
        if is_excluded_sic(sic_int, config.excluded_sic_ranges):
            continue

        companies_meta.append({
            "cik": row.cik,
            "ticker": row.ticker,
            "name": row.name,
            "sic": sic_int,
        })

        filings = extract_10k_filings(
            subs,
            config.start_year,
            config.end_year,
            config.form_types,
        )
        for f in filings.itertuples(index=False):
            all_filings.append({
                "cik": row.cik,
                "ticker": row.ticker,
                "accession_number": f.accessionNumber,
                "form_type": f.form,
                "filing_date": str(f.filingDate),
                "period_of_report": str(f.reportDate),
                "primary_document": f.primaryDocument,
            })

    filings_df = pd.DataFrame(all_filings)
    companies_df = pd.DataFrame(companies_meta)
    logger.info("Found %d candidate filings across %d companies",
                len(filings_df), len(companies_df))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    companies_df.to_parquet(DATA_DIR / "companies.parquet", index=False)
    filings_df.to_parquet(DATA_DIR / "candidate_filings.parquet", index=False)

    with db.connect() as conn:
        companies_df.to_sql("companies", conn, if_exists="replace", index=False)

    return filings_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = UniverseConfig.load()
    db = MetadataStore(DATA_DIR / "metadata.db")
    # DEV MODE: start with 20 companies to verify the pipeline works
    # Remove limit_companies arg for full run
    build_universe(config, db, limit_companies=500)
