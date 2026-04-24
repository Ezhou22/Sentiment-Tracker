"""Inspect parse quality across the corpus.

Read-only reporting tool. Run after `parse` to see:
- How many filings parsed cleanly vs. with flags
- Which flag types are most common
- Word count distributions per section
- Suspicious outliers worth investigating manually

This is your early-warning system. If 40% of Item 1A extractions are
below the minimum word count, something is systematically wrong with
the extractor and you want to know before you compute features on it.
"""
from __future__ import annotations

import logging

import pandas as pd

from src.common.config import DATA_DIR
from src.common.metadata import MetadataStore

logger = logging.getLogger(__name__)

PARSED_DIR = DATA_DIR / "parsed"


def load_all_parsed() -> pd.DataFrame:
    """Concatenate all parsed/year=*/sections.parquet files."""
    if not PARSED_DIR.exists():
        return pd.DataFrame()
    parts = list(PARSED_DIR.glob("year=*/sections.parquet"))
    if not parts:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def load_filing_metadata() -> pd.DataFrame:
    """Load small filing metadata needed to classify parse-quality issues."""
    db_path = DATA_DIR / "metadata.db"
    if not db_path.exists():
        return pd.DataFrame()
    db = MetadataStore(db_path)
    with db.connect() as conn:
        rows = conn.execute("""
            SELECT accession_number, form_type, primary_doc_url, local_path
            FROM filings
        """).fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def add_filing_metadata(df: pd.DataFrame) -> pd.DataFrame:
    metadata = load_filing_metadata()
    if metadata.empty:
        return df
    return df.merge(metadata, on="accession_number", how="left")


def report() -> None:
    df = load_all_parsed()
    if df.empty:
        print("No parsed data found. Run parse first.")
        return
    df = add_filing_metadata(df)

    print(f"\n{'='*60}")
    print(f"PARSE QUALITY REPORT")
    print(f"{'='*60}")
    print(f"Total section extractions: {len(df)}")
    print(f"Unique filings:            {df['accession_number'].nunique()}")
    print(f"Year range:                {df['filing_date'].min()[:4]}-{df['filing_date'].max()[:4]}")

    print(f"\n--- By section ---")
    for section in df["section_name"].unique():
        sub = df[df["section_name"] == section]
        flagged = sub[sub["parse_flags"] != ""]
        print(f"  {section}:")
        print(f"    Extractions:     {len(sub)}")
        print(f"    Flagged:         {len(flagged)} ({100*len(flagged)/len(sub):.1f}%)")
        print(f"    Word count:      median={sub['word_count'].median():.0f}, "
              f"p5={sub['word_count'].quantile(0.05):.0f}, "
              f"p95={sub['word_count'].quantile(0.95):.0f}")

    print(f"\n--- Flag frequency ---")
    all_flags: list[str] = []
    for flags_str in df["parse_flags"]:
        if flags_str:
            all_flags.extend(flags_str.split(","))
    flag_counts = pd.Series(all_flags).value_counts()
    # below_min_words_<N> flags are frequent but noisy; bucket them
    flag_counts.index = [
        f.split("_")[0] + "_" + f.split("_")[1] if f.startswith("below_min") or f.startswith("above_max")
        else f
        for f in flag_counts.index
    ]
    flag_counts = flag_counts.groupby(level=0).sum().sort_values(ascending=False)
    for flag, count in flag_counts.items():
        print(f"  {flag}: {count}")

    empty = df[df["word_count"] == 0].copy()
    empty_counts = empty.groupby("accession_number").size()
    section_count = df["section_name"].nunique()
    all_empty_accessions = set(empty_counts[empty_counts == section_count].index)
    all_empty = df[df["accession_number"].isin(all_empty_accessions)].copy()

    if not all_empty.empty:
        filings = all_empty.drop_duplicates("accession_number")
        amendments = filings[filings["form_type"].eq("10-K/A")]
        non_amendments = filings[~filings["form_type"].eq("10-K/A")]

        print(f"\n--- All-empty filings ---")
        print(f"  Total:              {len(filings)}")
        print(f"  10-K/A amendments:  {len(amendments)}")
        print(f"  Other form types:   {len(non_amendments)}")
        if len(amendments) > 0:
            print("  Note: all-empty 10-K/A rows are usually exhibit-only amendments,")
            print("        not parser failures. Exclude them from the study universe.")
        if len(non_amendments) > 0:
            cols = ["cik", "accession_number", "form_type", "filing_date"]
            print("\n  Non-amendment all-empty filings to inspect:")
            print(non_amendments[cols].head(10).to_string(index=False))

    print(f"\n--- Suspicious filings (multiple flags) ---")
    flagged = df[
        df["parse_flags"].str.contains(",", na=False)
        & ~df["accession_number"].isin(all_empty_accessions)
    ].copy()
    if len(flagged) > 0:
        flagged["flag_count"] = flagged["parse_flags"].str.count(",") + 1
        worst = flagged.nlargest(5, "flag_count")[
            ["cik", "accession_number", "section_name", "word_count", "parse_flags"]
        ]
        print(worst.to_string(index=False))
    else:
        print("  None.")

    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    report()
