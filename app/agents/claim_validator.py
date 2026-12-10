
import json
import re
from pathlib import Path

from langchain_ollama import ChatOllama


# --------------------------------------------------
# Configuration
# --------------------------------------------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
)

CITATION_PATTERN = re.compile(
    r"\[([^,\[\]]+\.pdf),\s*p\.\s*(\d+)\]",
    re.IGNORECASE,
)


# --------------------------------------------------
# Report sentence extraction
# --------------------------------------------------


def extract_report_sentences(report: str) -> list[str]:
    """Extract sentences while preserving citations across line breaks."""

    citation_placeholders = {}

    def protect_citation(match):
        key = f"CITATIONPLACEHOLDER{len(citation_placeholders)}"
        citation_placeholders[key] = match.group(0)
        return key

    # Protect PDF citations.
    report = re.sub(
        r"\[[^\]\n]*?\.pdf\s*,\s*p\.\s*\d+\s*\]",
        protect_citation,
        report,
        flags=re.IGNORECASE,
    )

    lines = []

    for line in report.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("#") or line.startswith(">"):
            continue

        if re.fullmatch(r"[-*_]{3,}", line):
            continue

        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+\.\s+", "", line)

        lines.append(line)

    # Join wrapped lines into paragraphs.
    text = " ".join(lines)

    parts = re.split(r"(?<=[.!?])\s+", text)

    sentences = []

    for part in parts:
        part = part.strip()

        for key, citation in citation_placeholders.items():
            part = part.replace(key, citation)

        if part:
            sentences.append(part)

    return sentences



# --------------------------------------------------
# JSON parsing
# --------------------------------------------------

def parse_json_response(content: str) -> dict:
    """Parse a JSON object returned by the local LLM."""

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model response.")

    result = json.loads(content[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")

    return result


# --------------------------------------------------
# Claim verification
# --------------------------------------------------

def validate_claims(
    report: str,
    evidence: list[dict],
    critique: dict | None = None,
) -> dict:
    """
    Check whether cited report sentences are supported by their
    cited passages. Flag sentences without citations separately.

    This is an LLM-assisted review, not a formal proof of truth.
    """

    sentences = extract_report_sentences(report)

    evidence_by_id = {
        index: item
        for index, item in enumerate(evidence, start=1)
    }

    # Determine which evidence IDs the critic accepted.
    accepted_ids = set()

    if isinstance(critique, dict):
        reviews = critique.get("task_reviews", [])

        if isinstance(reviews, list):
            for review in reviews:
                if not isinstance(review, dict):
                    continue

                if review.get("status") not in {
                    "supported",
                    "partial",
                }:
                    continue

                ids = review.get("evidence_ids", [])

                if isinstance(ids, list):
                    for evidence_id in ids:
                        if (
                            isinstance(evidence_id, int)
                            and not isinstance(evidence_id, bool)
                            and evidence_id in evidence_by_id
                        ):
                            accepted_ids.add(evidence_id)

    results = []
    claims_for_llm = []

    # --------------------------------------------------
    # Resolve each sentence to its cited passages.
    # --------------------------------------------------

    for sentence_id, sentence in enumerate(sentences, start=1):
        citations = CITATION_PATTERN.findall(sentence)

        if not citations:
            results.append({
                "sentence_id": sentence_id,
                "sentence": sentence,
                "status": "uncited",
                "reason": "No source citation was found.",
                "citations": [],
            })
            continue

        cited_passages = []
        missing_citations = []
        rejected_citations = []

        for source, page in citations:
            source = Path(source.strip()).name
            page = str(page).strip()

            matching = [
                (evidence_id, item)
                for evidence_id, item in evidence_by_id.items()
                if Path(
                    str(item.get("source", "")).strip()
                ).name == source
                and str(item.get("page", "")).strip() == page
            ]

            if not matching:
                missing_citations.append(
                    f"[{source}, p. {page}]"
                )
                continue

            # If critic information is available, prefer passages
            # explicitly accepted by the critic.
            if isinstance(critique, dict):
                accepted_matching = [
                    (evidence_id, item)
                    for evidence_id, item in matching
                    if evidence_id in accepted_ids
                ]

                if not accepted_matching:
                    rejected_citations.append(
                        f"[{source}, p. {page}]"
                    )
                    continue

                matching = accepted_matching

            for evidence_id, item in matching:
                cited_passages.append({
                    "evidence_id": evidence_id,
                    "source": source,
                    "page": page,
                    "text": str(item.get("text", ""))[:2000],
                })

        if missing_citations:
            results.append({
                "sentence_id": sentence_id,
                "sentence": sentence,
                "status": "invalid_citation",
                "reason": (
                    "The cited source/page was not found in retrieved "
                    "evidence: " + ", ".join(missing_citations)
                ),
                "citations": citations,
            })
            continue

        if rejected_citations:
            results.append({
                "sentence_id": sentence_id,
                "sentence": sentence,
                "status": "critic_rejected",
                "reason": (
                    "No critic-accepted passage was available for: "
                    + ", ".join(rejected_citations)
                ),
                "citations": citations,
            })
            continue

        if not cited_passages:
            results.append({
                "sentence_id": sentence_id,
                "sentence": sentence,
                "status": "unverifiable",
                "reason": "No usable cited passages were available.",
                "citations": citations,
            })
            continue

        claims_for_llm.append({
            "sentence_id": sentence_id,
            "claim": sentence,
            "citations": citations,
            "passages": cited_passages,
        })

    # --------------------------------------------------
    # Ask the LLM to assess the supported claim set.
    # --------------------------------------------------

    if claims_for_llm:
        prompt = f"""
You are a strict scientific claim verifier.

For each report sentence, determine whether the supplied cited
passages support the complete claim.

Claims and their cited passages:
{json.dumps(claims_for_llm, indent=2, ensure_ascii=False)}

Use exactly one status per sentence:
- supported: the cited passage directly supports the claim.
- partially_supported: the passage supports only part of the claim.
- unsupported: the passage does not support the claim or contradicts it.
- unverifiable: the passage is too ambiguous to assess.

Rules:
- Evaluate the complete sentence, not just matching keywords.
- Do not use outside knowledge.
- A passage about identifying a star does not prove how it explodes.
- A model mentioned for one purpose does not prove other purposes.
- Do not infer details absent from the passage.
- Return every supplied sentence_id exactly once.
- Keep reasons concise and grounded in the passage.

Return valid JSON only:
{{
  "reviews": [
    {{
      "sentence_id": 1,
      "status": "unsupported",
      "reason": "The passage does not establish this claim."
    }}
  ]
}}
"""

        try:
            response = llm.invoke(prompt).content
            parsed = parse_json_response(response)
            reviews = parsed.get("reviews", [])

            if not isinstance(reviews, list):
                reviews = []

            reviews_by_id = {
                review.get("sentence_id"): review
                for review in reviews
                if isinstance(review, dict)
            }

        except (ValueError, json.JSONDecodeError) as error:
            print(f"Claim review parsing failed: {error}")
            reviews_by_id = {}

        for claim in claims_for_llm:
            review = reviews_by_id.get(claim["sentence_id"])

            if review is None:
                status = "unverifiable"
                reason = "The model did not return a valid review."
            else:
                status = str(
                    review.get("status", "unverifiable")
                ).lower().strip()

                if status not in {
                    "supported",
                    "partially_supported",
                    "unsupported",
                    "unverifiable",
                }:
                    status = "unverifiable"

                reason = str(review.get("reason", "")).strip()

            results.append({
                "sentence_id": claim["sentence_id"],
                "sentence": claim["claim"],
                "status": status,
                "reason": reason,
                "citations": claim["citations"],
            })

    # Preserve the original report order.
    results.sort(key=lambda item: item["sentence_id"])

    counts = {
        status: sum(
            1 for item in results if item["status"] == status
        )
        for status in [
            "supported",
            "partially_supported",
            "unsupported",
            "unverifiable",
            "uncited",
            "invalid_citation",
            "critic_rejected",
        ]
    }

    summary = {
        "sentences_checked": len(results),
        "counts": counts,
        "all_claims_supported": (
            len(results) > 0
            and all(
                item["status"] == "supported"
                for item in results
            )
        ),
        "results": results,
    }

    print("\n========== CLAIM VERIFICATION ==========")
    print(f"Sentences checked: {summary['sentences_checked']}")

    for status, count in counts.items():
        print(f"{status}: {count}")

    print(
        "\nAll sentences supported:",
        summary["all_claims_supported"],
    )

    for item in results:
        if item["status"] != "supported":
            print(
                f"\nSentence {item['sentence_id']} "
                f"[{item['status']}]"
            )
            print(item["sentence"])
            print(f"Reason: {item['reason']}")

    return summary


# --------------------------------------------------
# Standalone test
# --------------------------------------------------

if __name__ == "__main__":
    sample_evidence = [
        {
            "task": "Identify red supergiants",
            "source": "sample.pdf",
            "page": 5,
            "text": (
                "Red supergiants were selected using their predicted "
                "locations in colour-magnitude diagrams from "
                "PARSEC stellar isochrone models."
            ),
        }
    ]

    sample_critique = {
        "overall_status": "partial",
        "task_reviews": [
            {
                "task": "Identify red supergiants",
                "status": "supported",
                "evidence_ids": [1],
            }
        ],
    }

    sample_report = """
The study selected red supergiants using PARSEC isochrone models
[sample.pdf, p. 5].
PARSEC models prove that these stars explode as supernovae
[sample.pdf, p. 5].
"""

    result = validate_claims(
        sample_report,
        sample_evidence,
        sample_critique,
    )

    print("\nVerification summary:")
    print(json.dumps(result["counts"], indent=2))
