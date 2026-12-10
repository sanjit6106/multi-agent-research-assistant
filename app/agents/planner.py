
import json
import re
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


# Shared state passed between LangGraph nodes
class PlannerState(TypedDict):
    question: str
    research_tasks: list[str]


# Initialize the local LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
)


def plan_research(state: PlannerState) -> dict:
    """Break a research question into focused search tasks."""

    prompt = f"""
You are a research planning agent.

Break the user's research question into 3 to 5 focused,
independent search questions that can be answered using
academic research papers.

Rules:
- Preserve the user's main research objective.
- Each task should search for a specific piece of evidence.
- Avoid duplicate tasks.
- Return ONLY a valid JSON array of strings.
- Do not include Markdown or explanations.

Research question:
{state["question"]}

Example format:
[
  "What methods does the study use?",
  "What are the main experimental results?",
  "What limitations do the authors identify?"
]
"""

    response = llm.invoke(prompt)
    content = response.content.strip()

    # Handle accidental Markdown code fences
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    try:
        tasks = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Planner returned invalid JSON: {content}"
        ) from exc

    if (
        not isinstance(tasks, list)
        or not 3 <= len(tasks) <= 5
        or not all(isinstance(task, str) and task.strip()
                   for task in tasks)
    ):
        raise ValueError(
            f"Planner returned an invalid task list: {tasks}"
        )

    print("\nResearch tasks generated:")
    for index, task in enumerate(tasks, start=1):
        print(f"{index}. {task}")

    return {"research_tasks": tasks}


# Build the LangGraph workflow
workflow = StateGraph(PlannerState)

workflow.add_node("planner", plan_research)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", END)

planner_graph = workflow.compile()


if __name__ == "__main__":
    question = input("Enter your research question: ").strip()

    if not question:
        raise ValueError("Research question cannot be empty.")

    result = planner_graph.invoke({
        "question": question,
        "research_tasks": [],
    })

    print("\nPlanner completed successfully.")
