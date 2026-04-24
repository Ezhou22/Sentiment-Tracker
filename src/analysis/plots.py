"""Plots for the Phase 1 overview writeup.

With a larger corpus these become meaningful research outputs. With the
dev-mode 10 filings, they verify the end-to-end pipeline works.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.common.config import DATA_DIR

logger = logging.getLogger(__name__)

FEATURES_DIR = DATA_DIR / "features"
PLOTS_DIR = DATA_DIR / "plots"


def load_features() -> pd.DataFrame:
    path = FEATURES_DIR / "lm.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No features found at {path}. Run features first.")
    df = pd.read_parquet(path)
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    df["filing_year"] = df["filing_date"].dt.year
    return df


def plot_sentiment_over_time(df: pd.DataFrame, out_path: Path) -> None:
    """Average negative-word frequency per section, by filing year."""
    agg = (
        df.groupby(["filing_year", "section_name"])["Negative_freq"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for section in sorted(agg["section_name"].unique()):
        sub = agg[agg["section_name"] == section].sort_values("filing_year")
        ax.plot(sub["filing_year"], sub["Negative_freq"] * 100,
                marker="o", label=section)
    ax.set_xlabel("Filing year")
    ax.set_ylabel("Negative word frequency (%)")
    ax.set_title("Loughran-McDonald Negative Frequency Over Time")
    ax.legend(title="Section")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def plot_tone_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Distribution of tone scores by section."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sections = sorted(df["section_name"].unique())
    data = [df[df["section_name"] == s]["tone"].values for s in sections]
    ax.boxplot(data, labels=sections)
    ax.set_ylabel("Tone (pos - neg) / (pos + neg)")
    ax.set_title("Tone Distribution by Section")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def render_all() -> None:
    df = load_features()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_sentiment_over_time(df, PLOTS_DIR / "sentiment_over_time.png")
    plot_tone_distribution(df, PLOTS_DIR / "tone_distribution.png")

    # Print summary stats for the writeup
    print("\n=== FEATURE SUMMARY ===")
    print(f"Total section-filings: {len(df)}")
    print(f"Unique companies: {df['cik'].nunique()}")
    print(f"Year range: {df['filing_year'].min()}-{df['filing_year'].max()}\n")
    summary = (
        df.groupby("section_name")
        .agg(
            n=("cik", "size"),
            avg_words=("total_words", "mean"),
            avg_negative_pct=("Negative_freq", lambda x: 100 * x.mean()),
            avg_positive_pct=("Positive_freq", lambda x: 100 * x.mean()),
            avg_uncertainty_pct=("Uncertainty_freq", lambda x: 100 * x.mean()),
            avg_tone=("tone", "mean"),
        )
    )
    print(summary.to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    render_all()