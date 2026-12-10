
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.rag.pdf_loader import extract_pdf_text


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


class ResearchRetriever:
    """Build a searchable semantic index from research PDFs."""

    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)

        self.index = None
        self.chunks = []

    def chunk_pages(self, pages: list[dict]) -> list[dict]:
        """Split page text into overlapping chunks."""

        chunks = []

        for page in pages:
            text = page["text"]
            start = 0

            while start < len(text):
                end = min(start + CHUNK_SIZE, len(text))
                chunk_text = text[start:end].strip()

                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "page": page["page"],
                        "source": page["source"],
                    })

                if end == len(text):
                    break

                start = end - CHUNK_OVERLAP

        return chunks

    def build_index(self, pdf_path: str) -> int:
        """Extract a PDF, create embeddings, and build a FAISS index."""

        pages = extract_pdf_text(pdf_path)

        if not pages:
            raise ValueError(
                "No extractable text found in the PDF."
            )

        self.chunks = self.chunk_pages(pages)

        if not self.chunks:
            raise ValueError("No text chunks were created.")

        texts = [chunk["text"] for chunk in self.chunks]

        print(f"Creating embeddings for {len(texts)} chunks...")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        dimension = embeddings.shape[1]

        # Normalized vectors + inner product = cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(f"Index built with {self.index.ntotal} chunks.")

        return self.index.ntotal

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the most semantically relevant passages."""

        if self.index is None:
            raise RuntimeError(
                "Build the index before searching."
            )

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        query_embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        k = min(max(top_k, 1), self.index.ntotal)

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            result = self.chunks[int(idx)].copy()
            result["score"] = float(score)
            results.append(result)

        return results


if __name__ == "__main__":
    pdf_path = Path("data/sample.pdf")

    retriever = ResearchRetriever()
    total_chunks = retriever.build_index(str(pdf_path))

    print(f"\nIndexed {total_chunks} chunks.")

    question = input("\nAsk a question about the paper: ")

    results = retriever.search(question, top_k=3)

    print("\nMost relevant passages:")

    for i, result in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Similarity: {result['score']:.4f}")
        print(result["text"])
