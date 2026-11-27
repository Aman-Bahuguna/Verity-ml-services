# Verity ML Service

FastAPI-powered machine learning and RAG (Retrieval-Augmented Generation) backend service for **Verity — RAG-Powered Academic Query Assistant**.

## Features

- **FastAPI** framework for high-performance REST APIs
- **RAG Pipeline** powered by LangChain
- **Vector Search** with ChromaDB and Sentence Transformers / OpenAI embeddings
- **Document Ingestion** supporting PDF, DOCX, and PPTX formats

## Tech Stack

- **Framework**: FastAPI, Uvicorn
- **RAG & Orchestration**: LangChain, LangChain-OpenAI, LangChain-Community
- **Vector Store**: ChromaDB
- **Embeddings**: Sentence-Transformers / OpenAI Embeddings
- **Document Parsers**: PyPDF, python-docx, python-pptx
- **Data Validation**: Pydantic

## Getting Started

### Prerequisites

- Python 3.11+
- Virtual environment tool (`venv`)

### Installation

1. Create and activate a virtual environment:

   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Setup environment variables:

   ```bash
   cp .env.example .env
   ```

4. Run the development server:

   ```bash
   uvicorn main:app --reload --port 8000
   ```

5. Access interactive API documentation:
   - Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
   - ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

## API Endpoints

- `GET /health`: Health check endpoint.
- *(More routers for document ingestion and querying will be mounted under `/ingest` and `/query`)*
