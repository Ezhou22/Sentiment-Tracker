"""Download 10-K filings listed in candidate_filings.parquet.

Writes to data/raw/<cik>/<accession_number>/<primary_document> and records
each download in the filings table.

Idempotent: skips files already downloaded (checks both filesystem and DB).

SEC URL format:
  https://www.sec.gov/Archives/edgar/data/<cik_no_leading_zeros>/
  <accession_no_dashes>/<primary_document>
"""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from src.common.config import DATA_DIR, UniverseConfig
from src.common.metadata import MetadataStore
from src.common.sec_client import SECClient

logger = logging.getLogger(__name__)

RAW_DIR = DATA_DIR / "raw"


def build_filing_url(base: str, cik: str, accession: str, primary_doc: str) -> str:
    """Construct the archive URL for a primary filing document.

    The CIK in the URL has leading zeros stripped (unlike the JSON, where
    it's zero-padded to 10 digits). Accession number has its dashes removed.
    """
    cik_int = str(int(cik))
    accession_nodash = accession.replace("-", "")
    return f"{base}/{cik_int}/{accession_nodash}/{primary_doc}"


def local_path_for(cik: str, accession: str, primary_doc: str) -> Path:
    return RAW_DIR / cik / accession / primary_doc


def already_downloaded(db: MetadataStore, cik: str, accession: str) -> bool:
    with db.connect() as conn:
        row = conn.execute(
            "SELECT local_path FROM filings WHERE cik = ? AND accession_number = ?",
            (cik, accession),
        ).fetchone()
    if row is None:
        return False
    path = row["local_path"]
    return path is not None and Path(path).exists() and Path(path).stat().st_size > 0


def record_filing(db: MetadataStore, row: dict, local_path: Path, url: str) -> None:
    now = dt.datetime.utcnow().isoformat()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO filings
              (cik, accession_number, form_type, filing_date, period_of_report,
               primary_doc_url, local_path, market_cap_at_filing, ingest_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                row["cik"],
                row["accession_number"],
                row["form_type"],
                row["filing_date"],
                row.get("period_of_report"),
                url,
                str(local_path),
                now,
            ),
        )


def fetch_all(config: UniverseConfig, db: MetadataStore,
              candidate_path: Path | None = None,
              limit: int | None = None) -> dict:
    """Download all filings in the candidate list. Returns summary stats."""
    candidate_path = candidate_path or DATA_DIR / "candidate_filings.parquet"
    if not candidate_path.exists():
        raise FileNotFoundError(
            f"Expected {candidate_path}. Run build_universe first."
        )

    candidates = pd.read_parquet(candidate_path)
    if limit:
        candidates = candidates.head(limit)
        logger.warning("DEV MODE: limiting to first %d filings", limit)

    client = SECClient(config.user_agent, config.requests_per_second)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    stats = {"attempted": 0, "skipped": 0, "downloaded": 0, "failed": 0}

    for idx, row in enumerate(candidates.itertuples(index=False), 1):
        stats["attempted"] += 1
        if idx % 50 == 0:
            logger.info(
                "Progress: %d/%d (downloaded=%d, skipped=%d, failed=%d)",
                idx, len(candidates),
                stats["downloaded"], stats["skipped"], stats["failed"],
            )

        cik = row.cik
        accession = row.accession_number
        primary_doc = row.primary_document

        if not primary_doc or pd.isna(primary_doc):
            logger.debug("No primary doc listed for %s/%s; skipping", cik, accession)
            stats["failed"] += 1
            continue

        dest = local_path_for(cik, accession, primary_doc)
        url = build_filing_url(
            config.edgar_archives_base, cik, accession, primary_doc,
        )

        if already_downloaded(db, cik, accession) and dest.exists():
            stats["skipped"] += 1
            continue

        try:
            client.download_to_file(url, dest)
            record_filing(
                db,
                {
                    "cik": cik,
                    "accession_number": accession,
                    "form_type": row.form_type,
                    "filing_date": row.filing_date,
                    "period_of_report": getattr(row, "period_of_report", None),
                },
                dest, url,
            )
            stats["downloaded"] += 1
        except Exception as e:
            logger.warning("Failed %s/%s: %s", cik, accession, e)
            stats["failed"] += 1

    logger.info("Ingest complete: %s", stats)
    return stats


if __name__ == "__main__":
    from pathlib import Path
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DATA_DIR / "ingest.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger.info("Ingest starting. Log file: %s", log_path)
    config = UniverseConfig.load()
    db = MetadataStore(DATA_DIR / "metadata.db")
    fetch_all(config, db, limit=None)