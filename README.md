# Multi-Agent AI Research Assistant

An AI-powered research assistant that uses multiple specialized agents, Retrieval-Augmented Generation (RAG), and local Large Language Models (LLMs) to analyze academic research papers and generate evidence-based research reports.

## Overview

The Multi-Agent AI Research Assistant takes a research question, breaks it into smaller research tasks, retrieves relevant information from academic PDFs, evaluates the retrieved evidence, and generates a structured research report with citations.

The project uses a locally running LLM through Ollama, allowing research workflows to run without relying on paid LLM APIs.

## Key Features

- **Research Planning:** Breaks complex research questions into smaller, manageable research tasks.
- **Source Selection:** Selects relevant PDF research papers from the available documents.
- **PDF Processing:** Extracts text and page information from academic PDFs.
- **Semantic Search:** Retrieves relevant passages using sentence embeddings and FAISS.
- **Hybrid Retrieval:** Combines semantic search and BM25 keyword search.
- **Reranking:** Uses a Cross-Encoder to improve the relevance of retrieved passages.
- **Multi-Agent Architecture:** Uses specialized agents for planning, source selection, research, criticism, and report generation.
- **Evidence Evaluation:** Evaluates whether retrieved passages actually support each research task.
- **Citation Validation:** Checks citation references against retrieved source documents.
- **Claim Verification:** Evaluates individual report claims against available evidence.
- **Local LLM:** Uses Ollama to run Qwen locally.

## Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Research Planner]
    B --> C[Source Selector]
    C --> D[PDF Documents]
    D --> E[PDF Loader]
    E --> F[Multi-Document Retriever]
    F --> G[Semantic Search]
    F --> H[BM25 Search]
    G --> I[Hybrid Retrieval and Reranking]
    H --> I
    I --> J[Researcher Agent]
    J --> K[Critic Agent]
    K --> L[Report Writer]
    L --> M[Citation Validator]
    M --> N[Claim Validator]
    N --> O[Final Research Report]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Qwen 2.5 3B |
| Local LLM Runtime | Ollama |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| PDF Processing | PyMuPDF |
| API Framework | FastAPI |
| API Server | Uvicorn |

## Project Structure

```text
multi-agent-research-assistant/
│
├── app/
│   ├── agents/
│   │   ├── planner.py
│   │   ├── source_selector.py
│   │   ├── researcher.py
│   │   ├── critic.py
│   │   ├── report_writer.py
│   │   ├── research_pipeline.py
│   │   ├── citation_validator.py
│   │   └── claim_validator.py
│   │
│   ├── rag/
│   │   ├── pdf_loader.py
│   │   ├── retriever.py
│   │   ├── advanced_retriever.py
│   │   └── multi_document.py
│   │
│   └── api/
│       └── main.py
│
├── data/
│   ├── research_papers.pdf
│   └── indexes/
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The `data/` directory is excluded from Git. Add your own research PDFs locally.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multi-agent-research-assistant.git
cd multi-agent-research-assistant
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the required model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

### 5. Add research papers

Place your text-based research PDFs inside:

```text
data/
```

The application currently retrieves information from PDFs available in this directory.

## Running the Application

Start the FastAPI server:

```bash
uvicorn app.api.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## API Usage

### Research Endpoint

```http
POST /research
```

Example request:

```json
{
  "question": "What physical and evolutionary factors determine whether a red supergiant star explodes as a core-collapse supernova?"
}
```

The research pipeline processes the question and generates a structured research report using the available PDF documents.

## Current Development Status

| Component | Status |
|---|---|
| Research Planner | Implemented |
| Source Selector | Implemented |
| PDF Loader | Implemented |
| Semantic Retrieval | Implemented |
| BM25 Retrieval | Implemented |
| Hybrid Retrieval | Implemented |
| Cross-Encoder Reranking | Implemented |
| Researcher Agent | Implemented |
| Critic Agent | Implemented |
| Report Writer | Implemented |
| Citation Validator | Implemented |
| Claim Validator | Implemented |
| FastAPI Integration | Implemented |
| Automatic Research Paper Discovery | Planned |
| Automatic PDF Downloading | Planned |
| Web-Based User Interface | Planned |

## Future Improvements

- Integrate arXiv and Semantic Scholar APIs for automatic research paper discovery.
- Automatically download relevant academic PDFs.
- Improve source selection using paper titles, abstracts, and metadata.
- Add support for additional document formats.
- Build a web-based research dashboard.
- Improve evidence evaluation and factual consistency.
- Add automated evaluation datasets and retrieval benchmarks.

## Project Goal

The goal is to build a reliable, modular, and locally runnable multi-agent research system that can assist with academic literature analysis, evidence retrieval, and research report generation.

## License

This project is intended for educational, research, and portfolio purposes. A license can be added when the repository's distribution terms are decided.