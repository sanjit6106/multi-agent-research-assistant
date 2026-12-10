
import json
from pathlib import Path
from statistics import mean

from app.rag.multi_document import MultiDocumentRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "data" / "2601.00055v1.pdf"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "evaluation_questions.json"

TOP_K = 5
CANDIDATE_K = 20


def is_relevant(result, relevant_pages):
    """Check whether a retrieved passage comes from a labeled page."""
    try:
        page = int(result.get("page"))
    except (TypeError, ValueError):
        return False

    return page in relevant_pages


def calculate_metrics(results, relevant_pages, k=5):
    """Calculate page-level Recall@K and reciprocal rank."""
    relevant_pages = set(relevant_pages)

    if not relevant_pages:
        return 0.0, 0.0

    top_results = results[:k]

    retrieved_relevant_pages = {
        int(result["page"])
        for result in top_results
        if is_relevant(result, relevant_pages)
    }

    recall = len(retrieved_relevant_pages) / len(relevant_pages)

    reciprocal_rank = 0.0
    for rank, result in enumerate(results, start=1):
        if is_relevant(result, relevant_pages):
            reciprocal_rank = 1.0 / rank
            break

    return recall, reciprocal_rank


def evaluate_system(retriever, questions, use_reranker):
    all_recalls = []
    all_reciprocal_ranks = []

    mode = "With reranking" if use_reranker else "Without reranking"

    print(f"\n{'=' * 65}")
    print(mode)
    print(f"{'=' * 65}")

    for item in questions:
        results = retriever.search(
            item["question"],
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            source_filter=PDF_PATH.name,
            use_reranker=use_reranker,
        )

        relevant_pages = item["relevant_pages"]

        recall, reciprocal_rank = calculate_metrics(
            results, relevant_pages, TOP_K
        )

        all_recalls.append(recall)
        all_reciprocal_ranks.append(reciprocal_rank)

        print(f"\n{item['id']}: {item['question']}")
        print(f"Relevant pages: {relevant_pages}")
        print(f"Recall@{TOP_K}: {recall:.3f}")
        print(f"Reciprocal rank: {reciprocal_rank:.3f}")

        print("Retrieved pages:", [
            result.get("page") for result in results[:TOP_K]
        ])

    print(f"\nAverage Recall@{TOP_K}: {mean(all_recalls):.3f}")
    print(f"Mean Reciprocal Rank (MRR): "
          f"{mean(all_reciprocal_ranks):.3f}")

    return mean(all_recalls), mean(all_reciprocal_ranks)


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {QUESTIONS_PATH}"
        )

    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    retriever = MultiDocumentRetriever()
    retriever.add_pdf(str(PDF_PATH))

    baseline = evaluate_system(
        retriever, questions, use_reranker=False
    )

    reranked = evaluate_system(
        retriever, questions, use_reranker=True
    )

    print(f"\n{'=' * 65}")
    print("FINAL COMPARISON")
    print(f"{'=' * 65}")
    print(f"{'Metric':<25}{'Baseline':>15}{'Reranked':>15}")
    print("-" * 55)
    print(f"{'Recall@' + str(TOP_K):<25}"
          f"{baseline[0]:>15.3f}{reranked[0]:>15.3f}")
    print(f"{'MRR':<25}"
          f"{baseline[1]:>15.3f}{reranked[1]:>15.3f}")


if __name__ == "__main__":
    main()
