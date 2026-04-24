"""Readability features for 10-K sections.

Reference:
  Li, F. (2008). Annual report readability, current earnings, and earnings
  persistence. Journal of Accounting and Economics.

Computes three standard readability metrics plus basic structural features:
  fog_index              : Gunning Fog Index. Higher = harder to read.
                           (Li used this as primary measure.)
  flesch_kincaid_grade   : US school grade level required to understand.
  flesch_reading_ease    : 0-100 scale, higher = easier. Below 30 = "very
                           difficult", 10-Ks typically score 20-40.
  avg_sentence_length    : Mean words per sentence.
  pct_complex_words      : Fraction of words with 3+ syllables.

Output: data/features/readability.parquet with columns matching the LM
feature file for easy joining on (cik, accession_number, section_name).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src.common.config import DATA_DIR

logger = logging.getLogger(__name__)

PARSED_DIR = DATA_DIR / "parsed"
FEATURES_DIR = DATA_DIR / "features"


_WORD_RE = re.compile(r"\b[A-Za-z]+\b")
_SENTENCE_END_RE = re.compile(r"[.!?]+(?:\s|$)")
_VOWEL_GROUPS_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def count_syllables(word: str) -> int:
    """Estimate syllable count. Heuristic: count vowel groups, adjust for
    silent trailing 'e'. Minimum of 1 syllable per word.

    This is the standard approximation used in readability libraries —
    accurate to within ~5% vs. dictionary-based counts, which is fine
    for aggregate statistics across thousands of words.
    """
    word = word.lower()
    if not word:
        return 0
    vowel_groups = _VOWEL_GROUPS_RE.findall(word)
    count = len(vowel_groups)
    # Silent 'e' at end: "make" has 1 syllable, not 2
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def is_complex(word: str) -> bool:
    """Gunning Fog's definition: 3+ syllable words, excluding proper nouns
    (approximated by skipping capitalized words not at sentence start — we
    lowercase before calling, which means we DO count proper nouns here.
    This is a known limitation that biases Fog slightly upward for 10-Ks
    with many company names; consistent across the corpus so it doesn't
    affect relative comparisons).
    """
    return count_syllables(word) >= 3


def sentence_count(text: str) -> int:
    """Approximate sentence count from terminal punctuation.

    10-K text has many abbreviations (Inc., Co., U.S., etc.) that inflate
    naive counts. We accept the noise — it's consistent across the corpus.
    """
    count = len(_SENTENCE_END_RE.findall(text))
    return max(count, 1)


def compute_features(text: str) -> dict[str, float]:
    """Compute readability metrics for a single section text."""
    words = _WORD_RE.findall(text)
    n_words = len(words)
    n_sentences = sentence_count(text)

    if n_words == 0:
        return {
            "fog_index": 0.0,
            "flesch_kincaid_grade": 0.0,
            "flesch_reading_ease": 0.0,
            "avg_sentence_length": 0.0,
            "pct_complex_words": 0.0,
            "total_syllables": 0.0,
        }

    # Precompute per-word syllable counts (one pass)
    syllables = [count_syllables(w) for w in words]
    total_syllables = sum(syllables)
    n_complex = sum(1 for w in words if is_complex(w))

    avg_sent_len = n_words / n_sentences
    pct_complex = n_complex / n_words
    avg_syll_per_word = total_syllables / n_words

    # Gunning Fog: 0.4 * (avg_sentence_length + 100 * pct_complex_words)
    fog = 0.4 * (avg_sent_len + 100 * pct_complex)

    # Flesch-Kincaid Grade: 0.39 * ASL + 11.8 * ASW - 15.59
    fk_grade = 0.39 * avg_sent_len + 11.8 * avg_syll_per_word - 15.59

    # Flesch Reading Ease: 206.835 - 1.015 * ASL - 84.6 * ASW
    fk_ease = 206.835 - 1.015 * avg_sent_len - 84.6 * avg_syll_per_word

    return {
        "fog_index": fog,
        "flesch_kincaid_grade": fk_grade,
        "flesch_reading_ease": fk_ease,
        "avg_sentence_length": avg_sent_len,
        "pct_complex_words": pct_complex,
        "total_syllables": float(total_syllables),
    }


def load_parsed_sections() -> pd.DataFrame:
    parts = list(PARSED_DIR.glob("year=*/sections.parquet"))
    if not parts:
        raise FileNotFoundError("No parsed sections found. Run parse first.")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def compute_all() -> pd.DataFrame:
    sections = load_parsed_sections()
    logger.info("Computing readability for %d sections", len(sections))

    non_empty = sections[sections["text"].str.len() > 0].copy()
    rows: list[dict] = []
    for row in non_empty.itertuples(index=False):
        feats = compute_features(row.text)
        rows.append({
            "cik": row.cik,
            "accession_number": row.accession_number,
            "filing_date": row.filing_date,
            "section_name": row.section_name,
            **feats,
        })

    df = pd.DataFrame(rows)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "readability.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Wrote %d readability rows to %s", len(df), out_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    compute_all()