"""Loughran-McDonald (2011) sentiment features.

Computes category word counts and derived tone metrics for each parsed
section. This is the baseline sentiment signal — any fancier method
(FinBERT, LLM-extracted features) must beat this to justify its cost.

Reference:
  Loughran, T., & McDonald, B. (2011). When is a liability not a liability?
  Textual analysis, dictionaries, and 10-Ks. Journal of Finance.

Dictionary: https://sraf.nd.edu/loughran-mcdonald-master-dictionary/
Expects: data/dictionaries/LoughranMcDonald_MasterDictionary.csv
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.config import DATA_DIR

logger = logging.getLogger(__name__)

DICT_PATH = DATA_DIR / "dictionaries" / "LoughranMcDonald_MasterDictionary.csv"
FEATURES_DIR = DATA_DIR / "features"
PARSED_DIR = DATA_DIR / "parsed"

LM_CATEGORIES = [
    "Negative", "Positive", "Uncertainty", "Litigious",
    "Constraining", "Strong_Modal", "Weak_Modal",
]


@dataclass
class LMDictionary:
    """Set-based dictionary for O(1) word lookups.

    LM dictionary uses UPPERCASE words. We match case-insensitively by
    upcasing the input tokens.
    """
    categories: dict[str, set[str]]

    @classmethod
    def load(cls, path: Path | None = None) -> "LMDictionary":
        path = path or DICT_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"LM dictionary not found at {path}. Download from "
                "https://sraf.nd.edu/loughran-mcdonald-master-dictionary/ "
                "and place the Master Dictionary CSV there."
            )
        df = pd.read_csv(path)
        # Column names in the official CSV use these exact labels
        col_map = {
            "Negative": "Negative",
            "Positive": "Positive",
            "Uncertainty": "Uncertainty",
            "Litigious": "Litigious",
            "Constraining": "Constraining",
            "Strong_Modal": "Strong_Modal",
            "Weak_Modal": "Weak_Modal",
        }
        # Validate columns exist; LM occasionally renames between releases
        missing = [c for c in col_map.values() if c not in df.columns]
        if missing:
            raise ValueError(
                f"LM dictionary missing expected columns: {missing}. "
                f"Found columns: {list(df.columns)}"
            )

        categories: dict[str, set[str]] = {}
        for name, col in col_map.items():
            # A word belongs to a category if the column value > 0
            # (LM uses year-of-first-inclusion, not a binary flag)
            words = df.loc[df[col] > 0, "Word"].str.upper().tolist()
            categories[name] = set(words)
            logger.debug("LM %s: %d words", name, len(words))

        return cls(categories=categories)


# Tokenization: extract alphabetic tokens, upcase
_TOKEN_RE = re.compile(r"\b[A-Za-z]+\b")


def tokenize(text: str) -> list[str]:
    """Extract alphabetic tokens, upcased. Matches LM's preprocessing."""
    return [m.group().upper() for m in _TOKEN_RE.finditer(text)]


def compute_features(text: str, lm: LMDictionary) -> dict[str, float]:
    """Compute LM features for a single section's text.

    Returns dict with:
      total_words
      <category>_count (for each LM category)
      <category>_freq  (count / total_words, 0 if text is empty)
      tone             (pos - neg) / (pos + neg), 0 if denominator is 0
    """
    tokens = tokenize(text)
    total = len(tokens)

    out: dict[str, float] = {"total_words": float(total)}

    if total == 0:
        for cat in LM_CATEGORIES:
            out[f"{cat}_count"] = 0.0
            out[f"{cat}_freq"] = 0.0
        out["tone"] = 0.0
        return out

    # Count matches per category. Single pass through tokens.
    counts = {cat: 0 for cat in LM_CATEGORIES}
    for tok in tokens:
        for cat in LM_CATEGORIES:
            if tok in lm.categories[cat]:
                counts[cat] += 1

    for cat in LM_CATEGORIES:
        out[f"{cat}_count"] = float(counts[cat])
        out[f"{cat}_freq"] = counts[cat] / total

    pos = counts["Positive"]
    neg = counts["Negative"]
    out["tone"] = (pos - neg) / (pos + neg) if (pos + neg) > 0 else 0.0

    return out


def load_parsed_sections() -> pd.DataFrame:
    """Load all parsed sections across all years."""
    if not PARSED_DIR.exists():
        raise FileNotFoundError(f"No parsed data at {PARSED_DIR}. Run parse first.")
    parts = list(PARSED_DIR.glob("year=*/sections.parquet"))
    if not parts:
        raise FileNotFoundError("No parsed sections found.")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def compute_all() -> pd.DataFrame:
    """Compute LM features for every parsed section. Write to features/lm.parquet."""
    lm = LMDictionary.load()
    logger.info("LM dictionary loaded: %s",
                {k: len(v) for k, v in lm.categories.items()})

    sections = load_parsed_sections()
    logger.info("Loaded %d parsed sections", len(sections))

    # Skip sections with empty text (parse failures)
    non_empty = sections[sections["text"].str.len() > 0].copy()
    if len(non_empty) < len(sections):
        logger.warning("Skipping %d empty sections", len(sections) - len(non_empty))

    feature_rows: list[dict] = []
    for row in non_empty.itertuples(index=False):
        feats = compute_features(row.text, lm)
        feature_rows.append({
            "cik": row.cik,
            "accession_number": row.accession_number,
            "filing_date": row.filing_date,
            "section_name": row.section_name,
            **feats,
        })

    features_df = pd.DataFrame(feature_rows)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "lm.parquet"
    features_df.to_parquet(out_path, index=False)
    logger.info("Wrote %d feature rows to %s", len(features_df), out_path)

    return features_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    compute_all()