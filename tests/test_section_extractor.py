from src.common.metadata import MetadataStore
from src.parse.extract_sections import get_filings_to_parse


def test_get_filings_to_parse_filters_to_configured_form_types(tmp_path):
    db = MetadataStore(tmp_path / "metadata.db")
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO filings
              (cik, accession_number, form_type, filing_date, local_path)
            VALUES
              ('0000000001', '0000000001-24-000001', '10-K', '2024-02-01', 'a.htm'),
              ('0000000001', '0000000001-24-000002', '10-K/A', '2024-03-01', 'b.htm')
            """
        )

    filings = get_filings_to_parse(db, allowed_form_types=["10-K"])

    assert filings["accession_number"].tolist() == ["0000000001-24-000001"]
    assert filings["form_type"].tolist() == ["10-K"]


def test_get_filings_to_parse_filters_to_current_candidate_manifest(tmp_path):
    db = MetadataStore(tmp_path / "metadata.db")
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO filings
              (cik, accession_number, form_type, filing_date, local_path)
            VALUES
              ('0000000001', 'current-accession', '10-K', '2024-02-01', 'a.htm'),
              ('0000000001', 'stale-accession', '10-K', '2024-03-01', 'b.htm')
            """
        )

    candidate_path = tmp_path / "candidate_filings.parquet"
    import pandas as pd
    pd.DataFrame(
        [{"cik": "0000000001", "accession_number": "current-accession"}]
    ).to_parquet(candidate_path, index=False)

    filings = get_filings_to_parse(
        db,
        allowed_form_types=["10-K"],
        candidate_path=candidate_path,
    )

    assert filings["accession_number"].tolist() == ["current-accession"]
