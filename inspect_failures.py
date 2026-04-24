"""Inspect filings where all 3 sections failed to extract.

Shows file size, file path, and first 500 chars of the HTML so we can see
whether the downloaded file is a real 10-K or a wrapper/stub.
"""
import os
import sqlite3
from pathlib import Path

import pandas as pd

# Load parsed sections, find all-failed accessions
parts = [pd.read_parquet(p) for p in Path("data/parsed").glob("year=*/sections.parquet")]
df = pd.concat(parts, ignore_index=True)
empty = df[df["text"].str.len() == 0]
fails = empty.groupby("accession_number").size()
all_failed = fails[fails == 3].index.tolist()

print(f"Total filings where all 3 sections failed: {len(all_failed)}")
print(f"Inspecting first 5 examples:\n")

conn = sqlite3.connect("data/metadata.db")
q = (
    "SELECT cik, accession_number, filing_date, local_path FROM filings "
    "WHERE accession_number IN (" + ",".join(["?"] * 5) + ")"
)
rows = conn.execute(q, all_failed[:5]).fetchall()

for cik, acc, date, path in rows:
    print(f"{'='*70}")
    print(f"CIK: {cik}")
    print(f"Accession: {acc}")
    print(f"Date: {date}")
    print(f"Path: {path}")

    if not os.path.exists(path):
        print("FILE MISSING")
        continue

    size = os.path.getsize(path)
    print(f"Size: {size:,} bytes ({size/1024:.1f} KB)")

    # Read first 1500 chars to see what kind of doc this is
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read(1500)
    print(f"First 1500 chars:\n{content}\n")