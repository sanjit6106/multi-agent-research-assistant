
import re
from pathlib import Path


# Matches citations such as:
# [sample.pdf, p. 1]
# [2601.00055v1.pdf, p. 13]

CITATION_PATTERN = re.compile(
    r"\[([^,\[\]]+\.pdf),\s*p\.\s*(\d+)\]",
    re.IGNORECASE,
)


def validate_citations(
    report: str,
    evidence: list[dict],
    critique: dict | None = None,
) -> dict:
    """
    Validate report citations against retrieved evidence.

    When critique is supplied, distinguish citations backed by
    critic-accepted evidence from citations that refer only to
    evidence the critic did not accept.

    This validates traceability, not semantic entailment.
    """

    # --------------------------------------------------
    # 1. Index retrieved evidence by its stable ID
    # --------------------------------------------------

    evidence_by_id = {
        index: item
        for index, item in enumerate(evidence, start=1)
    }

    available_pairs = set()

    for item in evidence:
        source = Path(
            str(item.get("source", "")).strip()
        ).name

        page = str(item.get("page", "")).strip()

        if source and page:
            available_pairs.add((source, page))

    # --------------------------------------------------
    # 2. Determine which evidence IDs the critic accepted
    # --------------------------------------------------

    accepted_ids = set()
    unrelated_ids = set()
    critique_available = isinstance(critique, dict)

    if critique_available:
        task_reviews = critique.get("task_reviews", [])

        if isinstance(task_reviews, list):
            for review in task_reviews:
                if not isinstance(review, dict):
                    continue

                status = str(
                    review.get("status", "missing")
                ).lower().strip()

                # Only passages explicitly selected by a
                # supported/partial task review are accepted.
                if status not in {"supported", "partial"}:
                    continue

                ids = review.get("evidence_ids", [])

                if not isinstance(ids, list):
                    continue

                for evidence_id in ids:
                    if (
                        isinstance(evidence_id, int)
                        and not isinstance(evidence_id, bool)
                        and evidence_id in evidence_by_id
                    ):
                        accepted_ids.add(evidence_id)

        raw_unrelated = critique.get(
            "unrelated_evidence_ids", []
        )

        if isinstance(raw_unrelated, list):
            unrelated_ids = {
                evidence_id
                for evidence_id in raw_unrelated
                if (
                    isinstance(evidence_id, int)
                    and not isinstance(evidence_id, bool)
                    and evidence_id in evidence_by_id
                )
            }

    accepted_pairs = set()
    rejected_pairs = set()

    for evidence_id, item in evidence_by_id.items():
        source = Path(
            str(item.get("source", "")).strip()
        ).name

        page = str(item.get("page", "")).strip()

        if not source or not page:
            continue

        pair = (source, page)

        if evidence_id in accepted_ids:
            accepted_pairs.add(pair)

        if evidence_id in unrelated_ids:
            rejected_pairs.add(pair)

    # --------------------------------------------------
    # 3. Extract and classify report citations
    # --------------------------------------------------

    citations = CITATION_PATTERN.findall(report)

    valid = []
    unsupported = []
    invalid = []
    unverified = []

    for source, page in citations:
        source = Path(source.strip()).name
        page = page.strip()
        citation = (source, page)

        # No matching source/page was retrieved.
        if citation not in available_pairs:
            invalid.append(citation)
            continue

        # Without critic output, traceability can be checked,
        # but critic acceptance cannot be determined.
        if not critique_available:
            unverified.append(citation)
            valid.append(citation)
            continue

        # At least one passage from this source/page was
        # accepted by the critic for a task.
        if citation in accepted_pairs:
            valid.append(citation)
            continue

        # A matching source/page exists, but no accepted
        # evidence supports this citation.
        unsupported.append(citation)

    # --------------------------------------------------
    # 4. Build the validation report
    # --------------------------------------------------

    if not critique_available:
        validation_mode = "traceability_only"
    else:
        validation_mode = "critic_aware"

    all_citations_valid = (
        len(citations) > 0
        and len(invalid) == 0
        and len(unsupported) == 0
        and len(unverified) == 0
    )

    result = {
        "citation_count": len(citations),
        "valid_citations": valid,
        "unsupported_citations": unsupported,
        "invalid_citations": invalid,
        "unverified_citations": unverified,
        "all_citations_valid": all_citations_valid,
        "validation_mode": validation_mode,
        "accepted_evidence_count": len(accepted_ids),
        "unrelated_evidence_count": len(unrelated_ids),
    }

    print("\n========== CITATION VALIDATION ==========")
    print(f"Validation mode: {validation_mode}")
    print(f"Citations found: {len(citations)}")
    print(f"Traceable and accepted: {len(valid)}")
    print(f"Unaccepted evidence: {len(unsupported)}")
    print(f"Unmatched citations: {len(invalid)}")
    print(f"Unverified citations: {len(unverified)}")
    print(f"All citations validated: {all_citations_valid}")

    if unsupported:
        print("\nCitations without critic-accepted evidence:")
        for citation in unsupported:
            print(f"- [{citation[0]}, p. {citation[1]}]")

    if invalid:
        print("\nCitations not found in retrieved evidence:")
        for citation in invalid:
            print(f"- [{citation[0]}, p. {citation[1]}]")

    return result


# --------------------------------------------------
# Standalone test
# --------------------------------------------------

if __name__ == "__main__":
    example_evidence = [
        {
            "source": "sample.pdf",
            "page": 1,
            "text": "A sample research method.",
        },
        {
            "source": "research.pdf",
            "page": 3,
            "text": "A second research passage.",
        },
    ]

    example_critique = {
        "overall_status": "partial",
        "task_reviews": [
            {
                "task": "Explain the sample method.",
                "status": "supported",
                "evidence_ids": [1],
            }
        ],
        "unrelated_evidence_ids": [2],
        "recommendations": [],
    }

    example_report = """
The method is described in [sample.pdf, p. 1].
This citation refers to rejected evidence [research.pdf, p. 3].
This page was not retrieved [research.pdf, p. 9].
"""

    result = validate_citations(
        example_report,
        example_evidence,
        example_critique,
    )

    print("\nFull result:")
    print(result)
