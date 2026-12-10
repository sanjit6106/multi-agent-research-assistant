
import pymupdf as fitz
from pathlib import Path


def extract_pdf_text(pdf_path: str) -> list[dict]:
    """Extract text from a PDF while preserving page numbers."""

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    with fitz.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text,
                    "source": path.name
                })

    return pages


if __name__ == "__main__":
    result = extract_pdf_text("data/sample.pdf")

    for page in result:
        print(f"\n--- Page {page['page']} ---")
        print(page["text"][:500])
