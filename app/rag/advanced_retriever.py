
import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.rag.pdf_loader import extract_pdf_text


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 keyword retrieval."""
    return re.findall(r"\b\w+\b", text.lower())


def file_sha256(path: Path) -> str:
    """Calculate a fingerprint of the source PDF."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


class AdvancedResearchRetriever:
    """Persistent hybrid retrieval using FAISS, BM25 and optional reranking."""

    def __init__(self, index_root: str = "data/indexes"):
        print("Loading embedding model...")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.index_root = Path(index_root)
        self.index_root.mkdir(parents=True, exist_ok=True)

        self.index = None
        self.chunks = []
        self.bm25 = None
        self.source_hash = None

    def chunk_pages(self, pages: list[dict]) -> list[dict]:
        """Create overlapping chunks while preserving page citations."""
        chunks = []

        for page in pages:
            text = page["text"]
            start = 0

            while start < len(text):
                end = min(start + CHUNK_SIZE, len(text))
                content = text[start:end].strip()

                if content:
                    chunks.append({
                        "text": content,
                        "page": page["page"],
                        "source": page["source"],
                    })

                if end == len(text):
                    break

                start = end - CHUNK_OVERLAP

        return chunks

    def _prepare_bm25(self):
        """Build the keyword index from stored chunks."""
        tokenized_chunks = [
            tokenize(chunk["text"]) for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_chunks)

    def _index_directory(self, pdf_path: Path) -> Path:
        """Keep a separate persistent index for each PDF."""
        return self.index_root / pdf_path.stem

    def build_or_load(self, pdf_path: str) -> int:
        """Load a matching saved index or build a new one."""
        path = Path(pdf_path)

        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"PDF not found: {path}")

        current_hash = file_sha256(path)
        directory = self._index_directory(path)
        faiss_path = directory / "index.faiss"
        metadata_path = directory / "metadata.json"

        # Reuse the index only when the source PDF is unchanged.
        if faiss_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )

                if metadata.get("source_hash") == current_hash:
                    saved_index = faiss.read_index(str(faiss_path))

                    saved_chunks = metadata["chunks"]

                    if (
                        saved_index.ntotal == len(saved_chunks)
                        and saved_index.ntotal > 0
                    ):
                        self.index = saved_index
                        self.chunks = saved_chunks
                        self.source_hash = current_hash
                        self._prepare_bm25()

                        print("Loaded existing persistent index.")
                        return len(self.chunks)

            except (OSError, ValueError, KeyError, RuntimeError):
                print("Saved index is invalid; rebuilding it.")

        print("Building a new index...")

        pages = extract_pdf_text(str(path))

        if not pages:
            raise ValueError("No extractable text found in the PDF.")

        self.chunks = self.chunk_pages(pages)

        if not self.chunks:
            raise ValueError("No chunks were created.")

        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.source_hash = current_hash

        # Save the vector index and its citation metadata.
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(faiss_path))

        metadata = {
            "source": path.name,
            "source_hash": current_hash,
            "embedding_model": EMBEDDING_MODEL,
            "chunks": self.chunks,
        }

        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self._prepare_bm25()

        print(f"Saved {len(self.chunks)} chunks to {directory}")

        return len(self.chunks)

    def search(
        self,
        question: str,
        top_k: int = 3,
        candidate_k: int = 10,
        use_reranker: bool = False,
    ) -> list[dict]:
        """Combine semantic and keyword retrieval using RRF."""

        if self.index is None or self.bm25 is None:
            raise RuntimeError("Call build_or_load() before searching.")

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be positive.")

        # 1. Semantic retrieval
        query_vector = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dense_k = min(candidate_k, self.index.ntotal)

        dense_scores, dense_indices = self.index.search(
            query_vector, dense_k
        )

        # 2. Keyword retrieval
        keyword_scores = self.bm25.get_scores(tokenize(question))

        keyword_indices = np.argsort(keyword_scores)[::-1][
            :min(candidate_k, len(self.chunks))
        ]

        # 3. Reciprocal Rank Fusion
        fused_scores = {}

        for rank, idx in enumerate(dense_indices[0], start=1):
            if idx >= 0:
                fused_scores[int(idx)] = (
                    fused_scores.get(int(idx), 0.0)
                    + 1.0 / (RRF_K + rank)
                )

        for rank, idx in enumerate(keyword_indices, start=1):
            fused_scores[int(idx)] = (
                fused_scores.get(int(idx), 0.0)
                + 1.0 / (RRF_K + rank)
            )

        ranked_indices = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        results = []

        for idx in ranked_indices:
            result = self.chunks[idx].copy()
            result["rrf_score"] = float(fused_scores[idx])
            result["dense_score"] = None
            results.append(result)

        dense_score_map = {
            int(idx): float(score)
            for idx, score in zip(dense_indices[0], dense_scores[0])
            if idx >= 0
        }

        for idx, result in zip(ranked_indices, results):
            result["dense_score"] = dense_score_map.get(idx)

        # 4. Optional cross-encoder reranking
        if use_reranker and results:
            from sentence_transformers import CrossEncoder

            if not hasattr(self, "_reranker"):
                print("Loading cross-encoder reranker...")
                self._reranker = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2"
                )

            pairs = [
                (question, result["text"]) for result in results
            ]

            scores = self._reranker.predict(pairs)

            for result, score in zip(results, scores):
                result["reranker_score"] = float(score)

            results.sort(
                key=lambda result: result["reranker_score"],
                reverse=True,
            )

        return results[:top_k]


if __name__ == "__main__":
    retriever = AdvancedResearchRetriever()

    retriever.build_or_load("data/sample.pdf")

    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = retriever.search(
            question,
            top_k=3,
            candidate_k=10,
            use_reranker=True,
        )

        for number, result in enumerate(results, start=1):
            print(f"\n--- Result {number} ---")
            print(f"Source: {result['source']}")
            print(f"Page: {result['page']}")
            print(f"RRF score: {result['rrf_score']:.5f}")

            if result["dense_score"] is not None:
                print(f"Dense score: {result['dense_score']:.4f}")

            print(result["text"])
