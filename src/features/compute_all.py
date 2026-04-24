"""Orchestrate all feature computations.

Runs Loughran-McDonald first, then readability, then YoY change features.
As features are added, this module coordinates them.

Each feature module writes to data/features/<feature_set>.parquet.
Analysis code joins them on (cik, accession_number, section_name).
"""
from __future__ import annotations

import logging

from src.features import change_features, loughran_mcdonald, readability

logger = logging.getLogger(__name__)


def compute_all() -> None:
    logger.info("Computing Loughran-McDonald features...")
    loughran_mcdonald.compute_all()

    logger.info("Computing readability features...")
    readability.compute_all()

    logger.info("Computing YoY change features...")
    change_features.compute_all()

    logger.info("All features computed.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    compute_all()