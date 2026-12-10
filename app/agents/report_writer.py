
import json
import re
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# Configuration
# --------------------------------------------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
)


# --------------------------------------------------
# Shared state
# --------------------------------------------------

class ReportState(TypedDict):
    question: str
    research_tasks: list[str]
    evidence: list[dict]
    critique: dict
    report: str


# --------------------------------------------------
# Report Writer Agent
# --------------------------------------------------

def build_evidence_sources(reviewed_evidence):
    """Build the source list using only accepted passages."""

    lines = ["## 3. Evidence and Sources"]
    found_evidence = False

    for item in reviewed_evidence:

        if item["status"] not in {"supported", "partial"}:
            continue

        passages = item["evidence"]

        if not passages:
            continue

        found_evidence = True

        lines.append("")
        lines.append(f"### {item['task']}")

        for passage in passages:
            source = passage["source"]
            page = passage["page"]
            evidence_id = passage["evidence_id"]

            lines.append(
                f"- [{source}, p. {page}] "
                f"(Evidence ID: {evidence_id})"
            )

    if not found_evidence:
        lines.append("")
        lines.append("No evidence passages were accepted.")

    return "\n".join(lines)


def replace_evidence_section(report, reviewed_evidence):
    """Replace the LLM-generated source section with verified data."""

    new_section = build_evidence_sources(reviewed_evidence)

    pattern = (
        r"(?ims)^##\s*3\.\s*Evidence and Sources\s*$"
        r".*?"
        r"(?=^##\s*4\.\s*Limitations and Unanswered Questions\s*$|\Z)"
    )

    if re.search(pattern, report):
        report = re.sub(
            pattern,
            lambda match: new_section + "\n\n",
            report,
            count=1,
        )
    else:
        report += "\n\n" + new_section

    return report

def write_report(state: ReportState) -> dict:

    question = state.get("question", "").strip()
    tasks = state.get("research_tasks", [])
    evidence = state.get("evidence", [])
    critique = state.get("critique", {})

    if not question:
        raise ValueError("Research question cannot be empty.")

    task_reviews = critique.get("task_reviews", [])

    if not isinstance(task_reviews, list):
        task_reviews = []

    # Map reviews to their research tasks.
    reviews_by_task = {
        review.get("task"): review
        for review in task_reviews
        if isinstance(review, dict)
    }

    # Evidence numbering must match the Critic Agent.
    evidence_by_id = {
        index: item
        for index, item in enumerate(evidence, start=1)
    }

    reviewed_evidence = []

    # --------------------------------------------------
    # Collect only accepted evidence
    # --------------------------------------------------

    for task in tasks:

        review = reviews_by_task.get(task, {})

        status = review.get("status", "missing")

        if status not in {"supported", "partial", "missing"}:
            status = "missing"

        evidence_ids = review.get("evidence_ids", [])

        if not isinstance(evidence_ids, list):
            evidence_ids = []

        accepted_passages = []

        # Missing tasks must NEVER contribute evidence.
        if status in {"supported", "partial"}:

            for evidence_id in evidence_ids:

                if (
                    not isinstance(evidence_id, int)
                    or isinstance(evidence_id, bool)
                ):
                    continue

                item = evidence_by_id.get(evidence_id)

                if not item:
                    continue

                # Evidence must belong to this exact task.
                if item.get("task") != task:
                    continue

                text = str(item.get("text", "")).strip()
                source = str(item.get("source", "")).strip()
                page = item.get("page")

                if not text or not source or page is None:
                    continue

                accepted_passages.append({
                    "evidence_id": evidence_id,
                    "source": source,
                    "page": page,
                    "text": text,
                })

        # No accepted passages means the task is unanswered.
        if not accepted_passages:
            status = "missing"

        reviewed_evidence.append({
            "task": task,
            "status": status,
            "reason": str(review.get("reason", "")),
            "gap": str(review.get("gap", "")),
            "evidence": accepted_passages,
        })

    # --------------------------------------------------
    # Calculate overall evidence status
    # --------------------------------------------------

    statuses = [
        item["status"]
        for item in reviewed_evidence
    ]

    if not statuses or all(s == "missing" for s in statuses):
        overall_status = "insufficient"

    elif all(s == "supported" for s in statuses):
        overall_status = "supported"

    else:
        overall_status = "partial"

    # --------------------------------------------------
    # Prepare evidence for the LLM
    # --------------------------------------------------

    evidence_payload = json.dumps(
        reviewed_evidence,
        indent=2,
        ensure_ascii=False,
    )

    # --------------------------------------------------
    # Report generation prompt
    # --------------------------------------------------

    prompt = f"""
You are a scientific research report writer.

Your job is to write a research report using ONLY the
evidence supplied below.

RESEARCH QUESTION:
{question}

OVERALL EVIDENCE STATUS:
{overall_status}

RESEARCH TASKS AND CRITIC-APPROVED EVIDENCE:
{evidence_payload}

REPORT FORMAT:

# Research Report

## 1. Executive Summary

Briefly summarize what the available evidence establishes.
Mention if the evidence is insufficient.

## 2. Research Findings

Discuss each research task separately.

For every task:

- State its status: Supported, Partially Supported, or Missing.
- Use only its accepted evidence.
- Add inline citations to every factual claim.
- If missing, explicitly state that the available papers
  do not provide sufficient evidence to answer it.

## 3. Evidence and Sources

List the actual sources and page numbers used.
Briefly explain what each cited passage establishes.

## 4. Limitations and Unanswered Questions

Explain which research tasks remain unanswered.
Identify what additional evidence would be needed.

STRICT RULES:

1. Do not use external knowledge or your own scientific
   knowledge to fill gaps.

2. Do not invent scientific facts, mechanisms, statistics,
   experiments, or conclusions.

3. A task marked missing MUST remain unanswered.

4. A task marked partially supported can only be discussed
   to the extent established by its accepted passages.

5. A task marked supported does not permit conclusions
   beyond what its accepted passages establish.

6. Never transfer evidence from one research task to another.

7. Never treat a keyword match as proof of a scientific claim.

8. Cite factual statements using this exact format:
   [filename.pdf, p. 2]

9. Use only the exact filenames and page numbers supplied.

10. Every factual finding must have an inline citation.

11. If the supplied evidence does not answer the main
    research question, explicitly acknowledge this.

12. Do not claim that a study proves something unless
    the supplied passage actually establishes it.

13. Do not invent additional sources or citations.

14. Keep findings separate from unanswered questions.

15. Do not turn a missing research task into a scientific
    conclusion.

Return Markdown only.
"""

    response = llm.invoke(prompt)

    report = response.content.strip()


    if not report:
        raise ValueError("Report writer returned an empty report.")
    report = replace_evidence_section(
    report,
    reviewed_evidence
)

    # --------------------------------------------------
    # Add deterministic evidence limitation notice
    # --------------------------------------------------

    if overall_status != "supported":

        notice = (
            "> **Evidence limitation:** The available evidence "
            "does not adequately answer every research task. "
            "Review the findings and limitations before treating "
            "any conclusion as established.\n\n"
        )

        report = notice + report

    print("\n========== GENERATED RESEARCH REPORT ==========\n")
    print(report)

    return {"report": report}


# --------------------------------------------------
# Report Writer LangGraph
# --------------------------------------------------

workflow = StateGraph(ReportState)

workflow.add_node("report_writer", write_report)

workflow.add_edge(START, "report_writer")
workflow.add_edge("report_writer", END)

report_writer_graph = workflow.compile()
