from src.ingest.build_universe import extract_10k_filings


def test_extract_10k_filings_respects_configured_form_types():
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0000000001-24-000001",
                    "0000000001-24-000002",
                    "0000000001-24-000003",
                ],
                "form": ["10-K", "10-K/A", "8-K"],
                "filingDate": ["2024-02-01", "2024-03-01", "2024-04-01"],
                "reportDate": ["2023-12-31", "2023-12-31", "2024-03-31"],
                "primaryDocument": ["annual.htm", "amendment.htm", "event.htm"],
                "primaryDocDescription": ["10-K", "10-K/A", "8-K"],
            }
        }
    }

    filings = extract_10k_filings(
        submissions,
        start_year=2024,
        end_year=2024,
        form_types=["10-K"],
    )

    assert filings["form"].tolist() == ["10-K"]
    assert filings["primaryDocument"].tolist() == ["annual.htm"]
