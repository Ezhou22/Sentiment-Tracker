"""Extract Item 1A (Risk Factors) and Item 7 (MD&A) from 10-K filings.

Strategy:
1. Load HTML, convert to plain text.
2. For each target section, find ALL header-pattern matches in the text.
3. The LAST match is the true section start (earlier matches are TOC entries).
4. The section ends at the first occurrence of ANY end-pattern found after
   the start (the nearest "next section" header wins).
5. Validate the extracted text against min_word_count; flag if suspicious.

Output: one parquet file per year at
  data/parsed/year=<YYYY>/sections.parquet
with columns: cik, accession_number, filing_date, section_name, text,
              word_count, parse_flags
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.config import (
    DATA_DIR,
    SectionSpec,
    load_section_specs,
    load_universe_form_types,
)
from src.common.metadata import MetadataStore
from src.parse.cleaner import html_to_text, word_count

logger = logging.getLogger(__name__)

PARSED_DIR = DATA_DIR / "parsed"
RAW_DIR = DATA_DIR / "raw"

# A section match needs at least this many chars between start and end
# to be considered real (guards against matching two TOC entries)
MIN_SECTION_CHARS = 1000


@dataclass
class ExtractedSection:
    section_name: str
    text: str
    word_count: int
    flags: list[str]


def find_all_matches(text: str, patterns: list[str]) -> list[re.Match]:
    """Find every match for any of the patterns in text. Returns sorted by position."""
    matches: list[re.Match] = []
    for pat in patterns:
        compiled = re.compile(pat, re.IGNORECASE)
        matches.extend(compiled.finditer(text))
    matches.sort(key=lambda m: m.start())
    return matches


def extract_section(text: str, spec: SectionSpec) -> ExtractedSection:
    """Extract a single section from cleaned 10-K text.

    Returns section with empty text + flags if extraction fails.
    """
    flags: list[str] = []

    header_matches = find_all_matches(text, spec.header_patterns)
    if not header_matches:
        return ExtractedSection(
            section_name=spec.name, text="", word_count=0,
            flags=["no_header_match"],
        )

    # Heuristic: the real section start is the LAST header match.
    # Earlier matches are typically table-of-contents references.
    # If only one match, that's the start.
    # If multiple matches are far apart (>MIN_SECTION_CHARS), the last one
    # is the section body. If they're all clustered (<MIN_SECTION_CHARS apart),
    # something odd is happening — flag it.
    if len(header_matches) > 1:
        last = header_matches[-1]
        second_last = header_matches[-2]
        if last.start() - second_last.start() < MIN_SECTION_CHARS:
            flags.append("clustered_headers")

    start_pos = header_matches[-1].end()

    # Find the earliest end-pattern match AFTER the start position
    end_matches = find_all_matches(text[start_pos:], spec.end_patterns)
    if end_matches:
        end_pos = start_pos + end_matches[0].start()
    else:
        # No end marker; take everything to end of document
        end_pos = len(text)
        flags.append("no_end_marker")

    section_text = text[start_pos:end_pos].strip()
    wc = word_count(section_text)

    if wc < spec.min_word_count:
        flags.append(f"below_min_words_{wc}")

    if wc > 50_000:
        # Suspicious — likely ate through to end of filing
        flags.append(f"above_max_words_{wc}")

    return ExtractedSection(
        section_name=spec.name,
        text=section_text,
        word_count=wc,
        flags=flags,
    )


def extract_all_sections(html: str, specs: list[SectionSpec]) -> list[ExtractedSection]:
    """Extract every configured section from a single filing's HTML."""
    text = html_to_text(html)
    return [extract_section(text, spec) for spec in specs]


def get_filings_to_parse(
    db: MetadataStore,
    allowed_form_types: list[str] | None = None,
    candidate_path: Path | None = None,
) -> pd.DataFrame:
    """Load the list of filings that have been downloaded but not yet parsed.

    For a Phase 1 pipeline we re-parse everything each run (cheap, keeps
    parser changes visible). A production pipeline would track parse state.
    """
    with db.connect() as conn:
        rows = conn.execute("""
            SELECT cik, accession_number, form_type, filing_date,
                   period_of_report, local_path
            FROM filings
            WHERE local_path IS NOT NULL
        """).fetchall()
    if not rows:
        return pd.DataFrame()
    filings = pd.DataFrame([dict(r) for r in rows])
    candidate_path = candidate_path or DATA_DIR / "candidate_filings.parquet"
    if candidate_path.exists():
        candidates = pd.read_parquet(candidate_path)
        current_accessions = set(candidates["accession_number"])
        before = len(filings)
        filings = filings[filings["accession_number"].isin(current_accessions)].copy()
        skipped = before - len(filings)
        if skipped:
            logger.info(
                "Skipping %d downloaded filings not in current candidate manifest",
                skipped,
            )
    if allowed_form_types is not None:
        before = len(filings)
        filings = filings[filings["form_type"].isin(allowed_form_types)].copy()
        skipped = before - len(filings)
        if skipped:
            logger.info(
                "Skipping %d downloaded filings outside configured form_types=%s",
                skipped,
                allowed_form_types,
            )
    return filings


def parse_all(db: MetadataStore, limit: int | None = None) -> dict:
    """Parse every downloaded filing; write results partitioned by year.

    Returns summary stats dict.
    """
    specs = load_section_specs()
    allowed_form_types = load_universe_form_types()
    filings = get_filings_to_parse(db, allowed_form_types)

    if filings.empty:
        logger.warning("No filings to parse. Run ingest first.")
        return {"attempted": 0, "parsed": 0, "failed": 0}

    if limit:
        filings = filings.head(limit)
        logger.warning("DEV MODE: limiting to first %d filings", limit)

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"attempted": 0, "parsed": 0, "failed": 0, "flagged": 0}
    results_by_year: dict[int, list[dict]] = {}

    for idx, row in enumerate(filings.itertuples(index=False), 1):
        stats["attempted"] += 1
        if idx % 25 == 0:
            logger.info("Parsed %d/%d filings", idx, len(filings))

        path = Path(row.local_path)
        if not path.exists():
            logger.warning("Missing file: %s", path)
            stats["failed"] += 1
            continue

        try:
            html = path.read_text(encoding="utf-8", errors="replace")
            sections = extract_all_sections(html, specs)
        except Exception as e:
            logger.warning("Parse failure %s: %s", path, e)
            stats["failed"] += 1
            continue

        stats["parsed"] += 1
        filing_year = int(row.filing_date[:4])

        for sec in sections:
            if sec.flags:
                stats["flagged"] += 1
            results_by_year.setdefault(filing_year, []).append({
                "cik": row.cik,
                "accession_number": row.accession_number,
                "filing_date": row.filing_date,
                "section_name": sec.section_name,
                "text": sec.text,
                "word_count": sec.word_count,
                "parse_flags": ",".join(sec.flags) if sec.flags else "",
            })

    # Write one parquet per year
    for year, rows in results_by_year.items():
        year_dir = PARSED_DIR / f"year={year}"
        year_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(year_dir / "sections.parquet", index=False)
        logger.info("Wrote %d section rows to year=%d", len(rows), year)

    logger.info("Parse complete: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    db = MetadataStore(DATA_DIR / "metadata.db")
    parse_all(db)
