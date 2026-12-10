
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.rag.advanced_retriever import AdvancedResearchRetriever


class MultiDocumentRetriever:
    """Search multiple PDFs with source filtering and reranking."""

    def __init__(self, index_root: str = "data/indexes"):
        self.index_root = index_root
        self.retrievers = {}
        self.reranker = None

    def add_pdf(self, pdf_path: str) -> int:
        path = Path(pdf_path)

        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF not found: {path}")

        key = str(path.resolve())

        if key not in self.retrievers:
            retriever = AdvancedResearchRetriever(
                index_root=self.index_root
            )
            retriever.build_or_load(str(path))
            self.retrievers[key] = retriever

        return len(self.retrievers[key].chunks)

    def search(
        self,
        question: str,
        top_k: int = 5,
        candidate_k: int = 10,
        source_filter: str = "all",
        use_reranker: bool = True,
    ) -> list[dict]:
        """Filter documents, fuse retrieval rankings, and rerank candidates."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be positive.")

        selected = {
            key: retriever
            for key, retriever in self.retrievers.items()
            if source_filter.lower() == "all"
            or Path(key).name.lower() == source_filter.lower()
        }

        if not selected:
            available = ", ".join(
                Path(key).name for key in self.retrievers
            )
            raise ValueError(
                f"No matching PDF: {source_filter}. "
                f"Available files: {available}"
            )

        # Retrieve candidates from each selected paper.
        merged = {}

        for retriever in selected.values():
            results = retriever.search(
                question,
                top_k=candidate_k,
                candidate_k=candidate_k,
            )

            for rank, result in enumerate(results, start=1):
                key = (
                    result["source"],
                    result["page"],
                    result["text"],
                )

                if key not in merged:
                    merged[key] = result.copy()
                    merged[key]["collection_rrf_score"] = 0.0

                merged[key]["collection_rrf_score"] += (
                    1.0 / (60 + rank)
                )

        candidates = sorted(
            merged.values(),
            key=lambda item: item["collection_rrf_score"],
            reverse=True,
        )

        # Rerank candidates using question-passage relevance.
        if use_reranker and candidates:
            if self.reranker is None:
                print("Loading cross-encoder reranker...")
                self.reranker = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2"
                )

            pairs = [
                (question, item["text"])
                for item in candidates
            ]

            scores = self.reranker.predict(pairs)

            for item, score in zip(candidates, scores):
                item["reranker_score"] = float(score)

            candidates.sort(
                key=lambda item: item["reranker_score"],
                reverse=True,
            )

        return candidates[:top_k]


if __name__ == "__main__":
    collection = MultiDocumentRetriever()

    pdf_files = sorted(Path("data").glob("*.pdf"))

    if not pdf_files:
        raise SystemExit("Add research PDFs to the data/ folder.")

    for pdf in pdf_files:
        count = collection.add_pdf(str(pdf))
        print(f"Indexed {pdf.name}: {count} chunks")

    print("\nAvailable research papers:")
    for pdf in pdf_files:
        print(f"- {pdf.name}")

    while True:
        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        source_filter = input(
            "Search which PDF? Enter filename or 'all': "
        ).strip()

        if not source_filter:
            source_filter = "all"

        try:
            results = collection.search(
                question,
                top_k=5,
                candidate_k=10,
                source_filter=source_filter,
                use_reranker=True,
            )

            print("\nMost relevant passages:")

            for i, result in enumerate(results, start=1):
                print(f"\n--- Result {i} ---")
                print(f"Source: {result['source']}")
                print(f"Page: {result['page']}")
                print(
                    "RRF score: "
                    f"{result['collection_rrf_score']:.5f}"
                )

                if "reranker_score" in result:
                    print(
                        "Reranker score: "
                        f"{result['reranker_score']:.4f}"
                    )

                print(result["text"])

        except ValueError as exc:
            print(f"Search error: {exc}")
