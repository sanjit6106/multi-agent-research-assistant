
import json
import re
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "qwen2.5:3b"

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
)


# --------------------------------------------------
# Shared LangGraph state
# --------------------------------------------------

class CriticState(TypedDict):
    question: str
    research_tasks: list[str]
    evidence: list[dict]
    critique: dict


# --------------------------------------------------
# JSON parsing
# --------------------------------------------------

def parse_critic_json(content: str) -> dict:
    """Extract a JSON object from the model response."""

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object found.")

    result = json.loads(content[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    return result


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def normalize_text(value) -> str:
    if isinstance(value, str):
        return value.strip()

    if value is None:
        return ""

    return str(value)


def normalize_quote(value) -> str:
    """Normalize whitespace and case for quote verification."""

    value = normalize_text(value)
    value = re.sub(r"\s+", " ", value)

    return value.lower().strip()


def quote_exists(quote: str, passage: str) -> bool:
    """Check whether the model's quote exists in the passage."""

    normalized_quote = normalize_quote(quote)
    normalized_passage = normalize_quote(passage)

    return (
        bool(normalized_quote)
        and normalized_quote in normalized_passage
    )


# --------------------------------------------------
# Evaluate one research task
# --------------------------------------------------

def evaluate_task(question, task, task_evidence):
    """Ask the critic to evaluate only one research task."""

    formatted_evidence = []

    for evidence_id, item in task_evidence:
        formatted_evidence.append({
            "evidence_id": evidence_id,
            "source": item.get("source", "Unknown"),
            "page": item.get("page", "Unknown"),
            "text": str(item.get("text", ""))[:1500],
        })

    prompt = f"""
You are a strict academic evidence reviewer.

Research question:
{question}

Research task to evaluate:
{task}

Retrieved passages:
{json.dumps(formatted_evidence, indent=2)}

Your job is to determine whether these passages directly answer
the research task.

Status definitions:

- supported: The passage directly answers the task with adequate evidence.
- partial: The passage directly supports only part of the task.
- missing: The passages do not provide relevant supporting evidence.

STRICT RULES:

1. Evaluate only the research task provided above.
2. Use only the supplied passage text.
3. A shared topic does not mean a passage supports a claim.
4. Mentioning a scientific model does not prove every prediction
   associated with that model.
5. Identifying a star or measuring its properties does not establish
   how or whether it will explode.
6. Evidence about star formation or binary interactions does not
   automatically establish a supernova explosion mechanism.
7. Do not use outside scientific knowledge.
8. Select an evidence ID only if its passage directly supports
   the research task.
9. For every selected evidence ID, provide an exact quote copied
   from that passage.
10. The quote must contain the actual information supporting the task.
11. If no passage directly supports the task, return "missing".
12. Do not invent quotes, facts, or citations.

Return ONLY valid JSON:

{{
  "status": "supported",
  "evidence_id": 1,
  "supporting_quote": "Exact sentence copied from the passage.",
  "reason": "Why this quote supports the research task.",
  "gap": "What additional evidence is needed, or an empty string."
}}

If evidence is insufficient, return:

{{
  "status": "missing",
  "evidence_id": null,
  "supporting_quote": "",
  "reason": "The passages do not directly answer the task.",
  "gap": "Describe the missing evidence."
}}
"""

    response = llm.invoke(prompt).content
    result = parse_critic_json(response)

    status = str(
        result.get("status", "missing")
    ).lower().strip()

    if status not in {"supported", "partial", "missing"}:
        status = "missing"

    evidence_id = result.get("evidence_id")
    quote = normalize_text(result.get("supporting_quote"))

    # Validate the selected evidence ID.
    valid_ids = {
        evidence_id_value
        for evidence_id_value, _ in task_evidence
    }

    if (
        not isinstance(evidence_id, int)
        or isinstance(evidence_id, bool)
        or evidence_id not in valid_ids
    ):
        status = "missing"
        evidence_id = None
        quote = ""

    # Verify that the exact quote exists in the selected passage.
    if evidence_id is not None:

        selected_passage = next(
            item
            for index, item in task_evidence
            if index == evidence_id
        )

        passage_text = str(
            selected_passage.get("text", "")
        )

        if not quote_exists(quote, passage_text):
            status = "missing"
            evidence_id = None
            quote = ""

    # Missing evidence must never be accepted.
    if status == "missing":
        evidence_id = None
        quote = ""

    return {
        "status": status,
        "evidence_ids": (
            [evidence_id] if evidence_id is not None else []
        ),
        "supporting_quotes": (
            [quote] if quote else []
        ),
        "reason": normalize_text(result.get("reason")),
        "gap": normalize_text(result.get("gap")),
    }


# --------------------------------------------------
# Critic Agent
# --------------------------------------------------

def critique_evidence(state: CriticState) -> dict:
    """Evaluate every research task separately."""

    question = state["question"]
    tasks = state.get("research_tasks", [])
    evidence = state.get("evidence", [])

    if not tasks:
        raise ValueError("No research tasks were provided.")

    normalized_reviews = []

    # Give every evidence passage a stable ID.
    evidence_with_ids = list(
        enumerate(evidence, start=1)
    )

    # Evaluate each task independently.
    for task_number, task in enumerate(tasks, start=1):

        print(
            f"\nEvaluating task {task_number}/{len(tasks)}..."
        )

        # Only passages retrieved for this task are considered.
        task_evidence = [
            (evidence_id, item)
            for evidence_id, item in evidence_with_ids
            if (
                item.get("task") == task
                and str(item.get("text", "")).strip()
            )
        ]

        if not task_evidence:
            review = {
                "task": task,
                "status": "missing",
                "evidence_ids": [],
                "supporting_quotes": [],
                "reason": "No passages were retrieved for this task.",
                "gap": "Retrieve relevant evidence from an appropriate source.",
            }

        else:
            try:
                result = evaluate_task(
                    question,
                    task,
                    task_evidence,
                )

                review = {
                    "task": task,
                    **result,
                }

            except Exception as error:
                print(f"Critic error: {error}")

                review = {
                    "task": task,
                    "status": "missing",
                    "evidence_ids": [],
                    "supporting_quotes": [],
                    "reason": "The critic could not validate the evidence.",
                    "gap": "Review the retrieved passages again.",
                }

        normalized_reviews.append(review)

    # --------------------------------------------------
    # Calculate overall evidence status
    # --------------------------------------------------

    statuses = [
        review["status"]
        for review in normalized_reviews
    ]

    if all(status == "missing" for status in statuses):
        overall_status = "insufficient"

    elif all(status == "supported" for status in statuses):
        overall_status = "supported"

    else:
        overall_status = "partial"

    # --------------------------------------------------
    # Identify unrelated evidence
    # --------------------------------------------------

    selected_ids = {
        evidence_id
        for review in normalized_reviews
        for evidence_id in review["evidence_ids"]
    }

    unrelated_ids = [
        evidence_id
        for evidence_id, _ in evidence_with_ids
        if evidence_id not in selected_ids
    ]

    # --------------------------------------------------
    # Build final critique
    # --------------------------------------------------

    recommendations = []

    for review in normalized_reviews:
        if review["status"] == "missing" and review["gap"]:
            recommendations.append(
                f"{review['task']}: {review['gap']}"
            )

    normalized_critique = {
        "overall_status": overall_status,
        "task_reviews": normalized_reviews,
        "unrelated_evidence_ids": unrelated_ids,
        "recommendations": recommendations,
    }

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n========== CRITIC REPORT ==========")

    for index, review in enumerate(
        normalized_reviews,
        start=1,
    ):
        print(f"\nTask {index}: {review['task']}")
        print(f"Status: {review['status']}")
        print(f"Evidence IDs: {review['evidence_ids']}")
        print(f"Supporting quotes: {review['supporting_quotes']}")
        print(f"Reason: {review['reason']}")
        print(f"Evidence gap: {review['gap']}")

    print("\nUnrelated evidence IDs:", unrelated_ids)

    print("\nRecommendations:")

    for recommendation in recommendations:
        print(f"- {recommendation}")

    print(f"\nFinal evidence status: {overall_status}")

    return {"critique": normalized_critique}


# --------------------------------------------------
# Critic LangGraph
# --------------------------------------------------

workflow = StateGraph(CriticState)

workflow.add_node("critic", critique_evidence)

workflow.add_edge(START, "critic")
workflow.add_edge("critic", END)

critic_graph = workflow.compile()


# --------------------------------------------------
# Standalone test
# --------------------------------------------------

if __name__ == "__main__":

    from app.agents.planner import planner_graph
    from app.agents.researcher import researcher_graph
    from app.agents.source_selector import source_selector_graph

    question = input(
        "Enter your research question: "
    ).strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"

    # Step 1: Generate research tasks.
    plan = planner_graph.invoke({
        "question": question,
        "research_tasks": [],
    })

    # Step 2: Select relevant sources.
    available_sources = sorted(
        path.name for path in data_dir.glob("*.pdf")
    )

    if not available_sources:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}"
        )

    selection = source_selector_graph.invoke({
        "question": question,
        "available_sources": available_sources,
        "selected_sources": [],
    })

    # Step 3: Retrieve evidence.
    research = researcher_graph.invoke({
        "question": question,
        "research_tasks": plan["research_tasks"],
        "selected_sources": selection["selected_sources"],
        "evidence": [],
    })

    # Step 4: Critique the evidence.
    result = critic_graph.invoke({
        "question": question,
        "research_tasks": plan["research_tasks"],
        "evidence": research["evidence"],
        "critique": {},
    })

    print("\n========== FINAL SUMMARY ==========")
    print(f"Selected PDFs: {selection['selected_sources']}")
    print(f"Research tasks: {len(plan['research_tasks'])}")
    print(f"Evidence passages: {len(research['evidence'])}")
    print(
        "Final evidence status:",
        result["critique"]["overall_status"],
    )
