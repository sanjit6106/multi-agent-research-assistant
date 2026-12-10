from app.agents.citation_validator import validate_citations


def test_valid_citation_is_traceable_but_unverified():
    report = (
        "The study uses HST F814W and JWST F200W filters "
        "[2601.00055v1.pdf, p. 3]."
    )

    evidence = [
        {
            "source": "2601.00055v1.pdf",
            "page": 3,
            "text": "The study uses HST F814W and JWST F200W photometry.",
        }
    ]

    result = validate_citations(report, evidence)

    assert result["citation_count"] == 1
    assert len(result["unverified_citations"]) == 1
    assert len(result["invalid_citations"]) == 0
    assert result["all_citations_valid"] is False


def test_invalid_page_is_detected():
    report = (
        "The study uses HST F814W and JWST F200W filters "
        "[2601.00055v1.pdf, p. 999]."
    )

    evidence = [
        {
            "source": "2601.00055v1.pdf",
            "page": 3,
            "text": "The study uses HST F814W and JWST F200W photometry.",
        }
    ]

    result = validate_citations(report, evidence)

    assert result["citation_count"] == 1
    assert result["all_citations_valid"] is False
    assert len(result["invalid_citations"]) > 0
