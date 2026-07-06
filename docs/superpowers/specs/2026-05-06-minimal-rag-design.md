# Minimal RAG Design

## Goal

Build a small command-line RAG project for a beginner. The project should ingest local Markdown or text files, store embeddings in a local vector database, and answer questions using retrieved context plus the OpenAI API.

## User Flow

1. Put source files in `docs/`.
2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
3. Run `python ingest.py` to index documents.
4. Run `python ask.py "question"` to retrieve relevant chunks and generate an answer.

## Architecture

The core RAG logic lives in small, testable modules under `rag_app/`.

- `rag_app/chunking.py` splits documents into overlapping text chunks.
- `rag_app/documents.py` loads `.md` and `.txt` files from the knowledge directory.
- `rag_app/prompting.py` formats the retrieved context and user question for the model.
- `ingest.py` coordinates document loading, chunking, OpenAI embeddings, and Chroma storage.
- `ask.py` coordinates vector search, prompt construction, and answer generation.

## Data Flow

Ingestion reads local files, chunks them, embeds each chunk with `text-embedding-3-small`, and stores chunk text plus source metadata in Chroma. Asking embeds the user question, queries Chroma for nearest chunks, passes those chunks to the OpenAI Responses API, and prints the answer with sources.

## Error Handling

The scripts should give plain beginner-friendly errors when documents are missing, `OPENAI_API_KEY` is not configured, or the vector index has not been created yet.

## Testing

Unit tests cover document chunking, document loading, and prompt formatting. External API calls and Chroma integration are kept in the CLI scripts so the first test suite can run without network access.
