"""SQLite-backed metadata store.

Holds:
- companies: universe membership
- filings: manifest of downloaded filings (idempotency + audit trail)
- runs: pipeline run log

Flat files for data, SQLite for metadata. Anything relational and small
goes here; anything large and immutable goes to parquet/raw files.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    cik TEXT PRIMARY KEY,
    ticker TEXT,
    name TEXT,
    sic INTEGER,
    first_seen_date TEXT,
    last_seen_date TEXT
);

CREATE TABLE IF NOT EXISTS filings (
    cik TEXT NOT NULL,
    accession_number TEXT NOT NULL,
    form_type TEXT NOT NULL,
    filing_date TEXT NOT NULL,
    period_of_report TEXT,
    primary_doc_url TEXT,
    local_path TEXT,
    market_cap_at_filing REAL,
    ingest_ts TEXT,
    PRIMARY KEY (cik, accession_number)
);

CREATE INDEX IF NOT EXISTS idx_filings_date ON filings(filing_date);
CREATE INDEX IF NOT EXISTS idx_filings_form ON filings(form_type);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage TEXT NOT NULL,
    started_ts TEXT NOT NULL,
    finished_ts TEXT,
    status TEXT,
    notes TEXT
);
"""


class MetadataStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()