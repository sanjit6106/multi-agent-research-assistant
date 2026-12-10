
from pathlib import Path
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class SourceSelectionState(TypedDict):
    question: str
    available_sources: list[str]
    selected_sources: list[str]


llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
)


def select_sources(state: SourceSelectionState) -> dict:
    """Choose PDFs that are relevant to the research question."""

    sources = state["available_sources"]

    if not sources:
        raise FileNotFoundError(
            f"No PDF sources were supplied from {DATA_DIR}"
        )

    prompt = f"""
You are a document-selection agent for an academic research assistant.

Research question:
{state["question"]}

Available PDF filenames:
{sources}

Select only documents likely to contain evidence relevant to the question.

Rules:
- Select only filenames from the provided list.
- Do not invent filenames.
- Select multiple PDFs only when they are relevant.
- Return ONLY a JSON array of filenames.
- If only one document is relevant, return one filename.

Example:
["2601.00055v1.pdf"]
"""

    response = llm.invoke(prompt).content.strip()

    import json
    import re

    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE,
    ).strip()

    try:
        selected = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid source-selector response: {response}"
        ) from exc

    if not isinstance(selected, list):
        raise ValueError("Source selection must be a JSON list.")

    # Enforce that the LLM cannot select nonexistent files.
    allowed = set(sources)
    selected = [
        name for name in selected
        if isinstance(name, str) and name in allowed
    ]

    if not selected:
        raise ValueError(
            "The source selector returned no valid PDF filenames."
        )

    print("\nSelected research sources:")
    for name in selected:
        print(f"- {name}")

    return {"selected_sources": selected}


workflow = StateGraph(SourceSelectionState)
workflow.add_node("source_selector", select_sources)

workflow.add_edge(START, "source_selector")
workflow.add_edge("source_selector", END)

source_selector_graph = workflow.compile()


if __name__ == "__main__":
    question = input("Enter your research question: ").strip()

    available_sources = sorted(
        path.name for path in DATA_DIR.glob("*.pdf")
    )

    result = source_selector_graph.invoke({
        "question": question,
        "available_sources": available_sources,
        "selected_sources": [],
    })

    print("\nSelection completed.")
    print(result["selected_sources"])
