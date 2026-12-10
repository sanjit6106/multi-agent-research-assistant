
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from app.agents.planner import plan_research
from app.agents.claim_validator import validate_claims
from app.agents.source_selector import select_sources
from app.agents.researcher import research_documents
from app.agents.critic import critique_evidence
from app.agents.report_writer import write_report
from app.agents.citation_validator import validate_citations

import json
# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


# --------------------------------------------------
# Shared pipeline state
# --------------------------------------------------

class ResearchPipelineState(TypedDict):
    question: str
    available_sources: list[str]
    selected_sources: list[str]
    research_tasks: list[str]
    evidence: list[dict]
    critique: dict
    report: str


# --------------------------------------------------
# Source selection node
# --------------------------------------------------

def run_source_selector(state: ResearchPipelineState) -> dict:
    """Supply available PDF filenames to the source selector."""

    available_sources = sorted(
        path.name for path in DATA_DIR.glob("*.pdf")
    )

    if not available_sources:
        raise FileNotFoundError(
            f"No PDF files found in {DATA_DIR}"
        )

    print("\nAvailable PDF sources:")
    for filename in available_sources:
        print(f"- {filename}")

    return select_sources({
        "question": state["question"],
        "available_sources": available_sources,
        "selected_sources": [],
    })


# --------------------------------------------------
# Build the main LangGraph workflow
# --------------------------------------------------

def build_research_pipeline():
    workflow = StateGraph(ResearchPipelineState)

    workflow.add_node("planner", plan_research)
    workflow.add_node("source_selector", run_source_selector)
    workflow.add_node("researcher", research_documents)
    workflow.add_node("critic", critique_evidence)
    workflow.add_node("report_writer", write_report)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "source_selector")
    workflow.add_edge("source_selector", "researcher")
    workflow.add_edge("researcher", "critic")
    workflow.add_edge("critic", "report_writer")
    workflow.add_edge("report_writer", END)

    return workflow.compile()


research_pipeline = build_research_pipeline()

def run_research(question: str) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    initial_state: ResearchPipelineState = {
        "question": question,
        "available_sources": [],
        "selected_sources": [],
        "research_tasks": [],
        "evidence": [],
        "critique": {},
        "report": "",
    }

    result = research_pipeline.invoke(initial_state)

    citation_report = validate_citations(
        result["report"],
        result["evidence"],
        result["critique"],
    )

    claim_report = validate_claims(
        result["report"],
        result["evidence"],
        result["critique"],
    )

    return {
        "question": question,
        "selected_sources": result["selected_sources"],
        "research_tasks": result["research_tasks"],
        "evidence": result["evidence"],
        "critique": result["critique"],
        "report": result["report"],
        "citation_validation": citation_report,
        "claim_validation": claim_report,
    }



# --------------------------------------------------
# Run the pipeline
# --------------------------------------------------

def main():
    question = input(
        "Enter your research question: "
    ).strip()

    if not question:
        raise ValueError(
            "Research question cannot be empty."
        )

    initial_state: ResearchPipelineState = {
        "question": question,
        "available_sources": [],
        "selected_sources": [],
        "research_tasks": [],
        "evidence": [],
        "critique": {},
        "report": "",
    }

    # Execute all five stages.
    result = research_pipeline.invoke(initial_state)

    # Validate report citations against retrieved evidence.
    citation_report = validate_citations(
        result["report"],
        result["evidence"],
        result["critique"],
    )

    print("\n" + "=" * 60)
    print("CITATION VALIDATION")
    print("=" * 60)

    print(
        "Citation count:",
        citation_report["citation_count"],
    )
    print(
        "All citations valid:",
        citation_report["all_citations_valid"],
    )
    print(
        "Invalid citations:",
        citation_report["invalid_citations"],
    )

    print("\nSelected PDF sources:")
    for source in result["selected_sources"]:
        print(f"- {source}")

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)

    print(
        f"Research tasks: {len(result['research_tasks'])}"
    )
    print(
        f"Evidence passages: {len(result['evidence'])}"
    )
    print(
        "Critic status:",
        result["critique"].get("overall_status", "Unknown"),
    )
    print(
        f"Report characters: {len(result['report'])}"
    )


if __name__ == "__main__":
    main()
