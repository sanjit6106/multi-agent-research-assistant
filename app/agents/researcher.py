
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from app.agents.source_selector import source_selector_graph
from app.rag.multi_document import MultiDocumentRetriever


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

TOP_K = 3
CANDIDATE_K = 20
USE_RERANKER = True


# --------------------------------------------------
# Shared LangGraph state
# --------------------------------------------------

class ResearchState(TypedDict):
    question: str
    research_tasks: list[str]
    selected_sources: list[str]
    evidence: list[dict]


# --------------------------------------------------
# Research Agent
# --------------------------------------------------

def research_documents(state: ResearchState) -> dict:
    """Retrieve evidence only from selected PDF sources."""

    selected_sources = state.get("selected_sources", [])

    if not selected_sources:
        raise ValueError(
            "No PDF sources selected. Run the source selector first."
        )

    # Validate selected PDF filenames.
    pdf_files = []

    for filename in selected_sources:
        if Path(filename).name != filename:
            raise ValueError(f"Invalid source filename: {filename}")

        pdf_path = DATA_DIR / filename

        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(
                f"Selected PDF does not exist: {pdf_path}"
            )

        pdf_files.append(pdf_path)

    tasks = state.get("research_tasks", [])

    if not tasks:
        raise ValueError("No research tasks were provided.")

    print("\nInitializing multi-document retriever...")

    retriever = MultiDocumentRetriever()

    # Load only PDFs selected by the source selector.
    for pdf_path in pdf_files:
        print(f"Loading selected PDF: {pdf_path.name}")
        retriever.add_pdf(str(pdf_path))

    all_evidence = []

    # FIX: Track duplicates separately for each research task.
    # A passage can now be linked to more than one task.
    seen_passages = set()

    # Retrieve evidence independently for every task.
    for task_number, task in enumerate(tasks, start=1):
        print(f"\nResearch task {task_number}: {task}")

        results = retriever.search(
            task,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            source_filter="all",
            use_reranker=USE_RERANKER,
        )

        if not results:
            print("No matching passages found.")
            continue

        for result in results:
            source = str(
                result.get("source", "Unknown source")
            )

            source_name = Path(source).name
            page = result.get("page", "Unknown page")
            passage = str(result.get("text", "")).strip()

            if not passage:
                continue

            # Reject evidence from unselected PDFs.
            if source_name not in selected_sources:
                print(f"Skipping unselected source: {source}")
                continue

            # FIX: Include the task in the key.
            # Identical passages retrieved for different tasks
            # will be preserved as separate task-evidence links.
            passage_key = (
                task,
                source_name,
                str(page),
                passage,
            )

            if passage_key in seen_passages:
                continue

            seen_passages.add(passage_key)

            all_evidence.append({
                "task": task,
                "source": source_name,
                "page": page,
                "text": passage,
                "rrf_score": result.get("rrf_score"),
                "reranker_score": result.get("reranker_score"),
            })

    # Display collected evidence.
    print(
        f"\nTotal task-evidence passages collected: "
        f"{len(all_evidence)}"
    )

    for index, item in enumerate(all_evidence, start=1):
        print(f"\nEvidence {index}")
        print(f"Task: {item['task']}")
        print(f"Source: {item['source']}")
        print(f"Page: {item['page']}")
        print(f"Passage: {item['text'][:500]}")

    return {"evidence": all_evidence}


# --------------------------------------------------
# Researcher LangGraph
# --------------------------------------------------

workflow = StateGraph(ResearchState)

workflow.add_node("researcher", research_documents)

workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", END)

researcher_graph = workflow.compile()


# --------------------------------------------------
# Standalone test
# --------------------------------------------------

if __name__ == "__main__":
    from app.agents.planner import planner_graph

    question = input(
        "Enter your research question: "
    ).strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    # Step 1: Generate research tasks.
    print("\n--- Step 1: Research planning ---")

    plan = planner_graph.invoke({
        "question": question,
        "research_tasks": [],
    })

    # Step 2: Select relevant PDFs.
    print("\n--- Step 2: Source selection ---")

    available_sources = sorted(
        path.name for path in DATA_DIR.glob("*.pdf")
    )

    if not available_sources:
        raise FileNotFoundError(
            f"No PDF files found in {DATA_DIR}"
        )

    selection = source_selector_graph.invoke({
        "question": question,
        "available_sources": available_sources,
        "selected_sources": [],
    })

    # Step 3: Retrieve evidence from selected PDFs.
    print("\n--- Step 3: Evidence retrieval ---")

    result = researcher_graph.invoke({
        "question": question,
        "research_tasks": plan["research_tasks"],
        "selected_sources": selection["selected_sources"],
        "evidence": [],
    })

    print("\nResearch retrieval complete.")
    print(f"Selected PDFs: {selection['selected_sources']}")
    print(f"Research tasks: {len(plan['research_tasks'])}")
    print(f"Evidence passages: {len(result['evidence'])}")
