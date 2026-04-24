"""Year-over-year change features for 10-K sections.

Cohen, Malloy, Nguyen (2020, "Lazy Prices"): changes in 10-K language
predict subsequent returns. This module computes, for each (cik, year)
filing, the change in Item_1A and Item_7 vs. the prior fiscal year's filing.

Features per (cik, accession, section):
  prior_accession           : the prior-year filing we compared against
  cosine_sim_tfidf          : TF-IDF cosine similarity [0, 1]
  jaccard_sim               : Jaccard similarity on unique word sets [0, 1]
  word_count_delta          : current words - prior words
  word_count_pct_change     : (current - prior) / prior
  novel_sentence_frac       : fraction of current sentences not in prior
  negative_freq_delta       : current Negative_freq - prior Negative_freq
  positive_freq_delta       : current Positive_freq - prior Positive_freq
  uncertainty_freq_delta    : current Uncertainty_freq - prior Uncertainty_freq
  tone_delta                : current tone - prior tone

Skips 10-K/A amendments when finding the "prior" filing — we compare to
the prior fiscal year's 10-K, not the immediately-preceding filing.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import DATA_DIR

logger = logging.getLogger(__name__)

PARSED_DIR = DATA_DIR / "parsed"
FEATURES_DIR = DATA_DIR / "features"

# Minimal stopword list. Full NLTK stopwords are ~180 words; this 60-word
# subset captures the most common noise without adding a dependency.
STOPWORDS = frozenset("""
a an and are as at be by for from has have he her his i in is it its of on
or our she that the their them they this to was we were will with would
you your but if not no so than then there these those which who whom
""".split())


_TOKEN_RE = re.compile(r"\b[a-z]{2,}\b")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens, 2+ chars, stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split text into sentences. Crude but sufficient for novelty scoring."""
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


# def tfidf_cosine(text_a: str, text_b: str) -> float:
#     """Cosine similarity between two documents under TF-IDF weighting.

#     Builds vocabulary from the union of both docs. Returns 0 if either doc
#     has no valid tokens (guards against empty sections).
#     """
#     tokens_a = tokenize(text_a)
#     tokens_b = tokenize(text_b)
#     if not tokens_a or not tokens_b:
#         return 0.0

#     vocab = sorted(set(tokens_a) | set(tokens_b))
#     vocab_idx = {w: i for i, w in enumerate(vocab)}
#     n_terms = len(vocab)

#     def term_freq(tokens: list[str]) -> np.ndarray:
#         tf = np.zeros(n_terms)
#         for t in tokens:
#             tf[vocab_idx[t]] += 1
#         return tf / len(tokens)

#     tf_a = term_freq(tokens_a)
#     tf_b = term_freq(tokens_b)

#     # IDF over just these two docs: word appears in 1 or 2 docs
#     # This is simplified vs. corpus-wide IDF but matches the pairwise framing
#     df = (tf_a > 0).astype(int) + (tf_b > 0).astype(int)
#     idf = np.log(2 / df)  # df is 1 or 2, so idf is log(2) or 0

#     vec_a = tf_a * idf
#     vec_b = tf_b * idf

#     norm_a = np.linalg.norm(vec_a)
#     norm_b = np.linalg.norm(vec_b)
#     if norm_a == 0 or norm_b == 0:
#         return 0.0
#     return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def jaccard(text_a: str, text_b: str) -> float:
    """Jaccard similarity: |A ∩ B| / |A ∪ B| on unique word sets."""
    set_a = set(tokenize(text_a))
    set_b = set(tokenize(text_b))
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def novel_sentence_fraction(current: str, prior: str) -> float:
    """Fraction of current's sentences not present verbatim in prior.

    Uses normalized sentence text (whitespace collapsed, lowercased).
    Returns 0 if current is empty.
    """
    def normalize(s: str) -> str:
        return " ".join(s.lower().split())

    cur_sents = {normalize(s) for s in sentences(current) if len(s) > 20}
    prior_sents = {normalize(s) for s in sentences(prior) if len(s) > 20}

    if not cur_sents:
        return 0.0
    novel = cur_sents - prior_sents
    return len(novel) / len(cur_sents)


def load_parsed_with_features() -> pd.DataFrame:
    """Load parsed sections joined with LM features.

    We need both: sections for text comparison, LM features for sentiment deltas.
    """
    parts = list(PARSED_DIR.glob("year=*/sections.parquet"))
    if not parts:
        raise FileNotFoundError("No parsed sections found. Run parse first.")
    sections = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    lm_path = FEATURES_DIR / "lm.parquet"
    if not lm_path.exists():
        raise FileNotFoundError("No LM features found. Run features first.")
    lm = pd.read_parquet(lm_path)

    # Join on (cik, accession, section)
    merged = sections.merge(
        lm[["cik", "accession_number", "section_name",
            "Negative_freq", "Positive_freq", "Uncertainty_freq", "tone"]],
        on=["cik", "accession_number", "section_name"],
        how="left",
    )
    merged["filing_date"] = pd.to_datetime(merged["filing_date"])
    return merged


def find_prior_filing(
    df_section: pd.DataFrame, current_idx: int
) -> pd.Series | None:
    """Given a section DataFrame for a single (cik, section), find the prior
    fiscal year's filing for the row at current_idx.

    Skips 10-K/A amendments that appear within ~90 days of the current filing
    (those are restatements of the same fiscal year).
    """
    row = df_section.iloc[current_idx]
    current_date = row["filing_date"]

    # Look for earlier filings
    priors = df_section[df_section["filing_date"] < current_date].copy()
    if priors.empty:
        return None

    # Drop filings within 90 days (likely amendments of the same FY)
    priors = priors[(current_date - priors["filing_date"]).dt.days > 90]
    if priors.empty:
        return None

    # Most recent qualifying prior
    return priors.sort_values("filing_date").iloc[-1]


def build_corpus_idf(texts: list[str]) -> tuple[dict[str, int], np.ndarray]:
    """Compute IDF over the full corpus of texts.

    Returns:
      vocab: dict mapping word -> column index
      idf:   np.ndarray of IDF weights, aligned with vocab
    """
    doc_freq: dict[str, int] = {}
    n_docs = 0
    for text in texts:
        if not text:
            continue
        n_docs += 1
        tokens = set(tokenize(text))
        for t in tokens:
            doc_freq[t] = doc_freq.get(t, 0) + 1

    if n_docs == 0:
        return {}, np.zeros(0)

    vocab = {w: i for i, w in enumerate(sorted(doc_freq.keys()))}
    idf = np.zeros(len(vocab))
    for w, df_count in doc_freq.items():
        # Smoothed IDF: log((1 + N) / (1 + df)) + 1, matches sklearn default
        idf[vocab[w]] = np.log((1 + n_docs) / (1 + df_count)) + 1
    return vocab, idf


def tfidf_vector(text: str, vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    """Build a TF-IDF vector for a single document against a fixed vocab."""
    tokens = tokenize(text)
    if not tokens:
        return np.zeros(len(vocab))
    vec = np.zeros(len(vocab))
    for t in tokens:
        if t in vocab:
            vec[vocab[t]] += 1
    vec = vec / len(tokens)  # normalize to term frequency
    vec = vec * idf
    return vec


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def compute_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute YoY change features. One row per (cik, accession, section)
    that has a qualifying prior filing.
    """
    results: list[dict] = []
    target_sections = ["Item_1A", "Item_7"]

    # Build corpus-wide IDF per section separately.
    # Item_1A and Item_7 have different vocabulary distributions, so
    # pooling them would dilute the weights.
    idf_by_section: dict[str, tuple[dict[str, int], np.ndarray]] = {}
    for section in target_sections:
        texts = df[df["section_name"] == section]["text"].dropna().tolist()
        idf_by_section[section] = build_corpus_idf(texts)
        vocab_size = len(idf_by_section[section][0])
        logger.info("Section %s corpus: %d docs, %d vocab terms",
                    section, len(texts), vocab_size)

    grouped = df[df["section_name"].isin(target_sections)].groupby(
        ["cik", "section_name"], sort=False
    )
    total_groups = len(grouped)
    logger.info("Computing change features for %d (cik, section) groups",
                total_groups)

    for i, ((cik, section), group) in enumerate(grouped, 1):
        if i % 50 == 0:
            logger.info("Processed %d/%d groups", i, total_groups)

        vocab, idf = idf_by_section[section]
        group = group.sort_values("filing_date").reset_index(drop=True)

        for idx in range(len(group)):
            prior = find_prior_filing(group, idx)
            if prior is None:
                continue

            current = group.iloc[idx]
            cur_text = current["text"] or ""
            prior_text = prior["text"] or ""
            if not cur_text or not prior_text:
                continue

            cur_vec = tfidf_vector(cur_text, vocab, idf)
            prior_vec = tfidf_vector(prior_text, vocab, idf)

            cur_wc = current["word_count"]
            prior_wc = prior["word_count"]

            results.append({
                "cik": cik,
                "accession_number": current["accession_number"],
                "filing_date": current["filing_date"].strftime("%Y-%m-%d"),
                "section_name": section,
                "prior_accession": prior["accession_number"],
                "prior_filing_date": prior["filing_date"].strftime("%Y-%m-%d"),
                "cosine_sim_tfidf": cosine_sim(cur_vec, prior_vec),
                "jaccard_sim": jaccard(cur_text, prior_text),
                "word_count_delta": cur_wc - prior_wc,
                "word_count_pct_change": (
                    (cur_wc - prior_wc) / prior_wc if prior_wc > 0 else np.nan
                ),
                "novel_sentence_frac": novel_sentence_fraction(cur_text, prior_text),
                "negative_freq_delta": current["Negative_freq"] - prior["Negative_freq"],
                "positive_freq_delta": current["Positive_freq"] - prior["Positive_freq"],
                "uncertainty_freq_delta": current["Uncertainty_freq"] - prior["Uncertainty_freq"],
                "tone_delta": current["tone"] - prior["tone"],
            })

    return pd.DataFrame(results)

def compute_all() -> pd.DataFrame:
    df = load_parsed_with_features()
    logger.info("Loaded %d section rows", len(df))

    changes = compute_change_features(df)
    logger.info("Computed %d change-feature rows", len(changes))

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "yoy_changes.parquet"
    changes.to_parquet(out_path, index=False)
    logger.info("Wrote %s", out_path)

    return changes


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    compute_all()