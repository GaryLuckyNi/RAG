# Minimal RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a beginner-friendly command-line RAG that indexes local docs and answers questions with OpenAI.

**Architecture:** Keep pure logic in `rag_app/` modules and orchestration in `ingest.py` and `ask.py`. Unit tests cover the pure logic without network calls.

**Tech Stack:** Python, OpenAI Python SDK, ChromaDB, python-dotenv, pytest.

---

## File Structure

- `rag_app/chunking.py`: text chunking with overlap.
- `rag_app/documents.py`: local `.md` and `.txt` discovery and loading.
- `rag_app/prompting.py`: prompt assembly from retrieved chunks.
- `ingest.py`: ingestion CLI using OpenAI embeddings and Chroma.
- `ask.py`: question CLI using Chroma retrieval and OpenAI Responses API.
- `tests/`: unit tests for core logic.

## Tasks

### Task 1: Project Skeleton And Chunking

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `rag_app/__init__.py`
- Create: `rag_app/chunking.py`
- Create: `tests/test_chunking.py`

- [ ] Write tests for splitting short text, splitting long text, and validating overlap.
- [ ] Run `python -m pytest tests/test_chunking.py -v` and confirm the tests fail before implementation exists.
- [ ] Implement `chunk_text`.
- [ ] Run the test again and confirm it passes.

### Task 2: Document Loading

**Files:**
- Create: `rag_app/documents.py`
- Create: `tests/test_documents.py`

- [ ] Write tests for loading only `.md` and `.txt` files and preserving source paths.
- [ ] Run `python -m pytest tests/test_documents.py -v` and confirm the tests fail before implementation exists.
- [ ] Implement `load_documents`.
- [ ] Run the test again and confirm it passes.

### Task 3: Prompt Formatting

**Files:**
- Create: `rag_app/prompting.py`
- Create: `tests/test_prompting.py`

- [ ] Write tests for including source names, chunk text, and the user question.
- [ ] Run `python -m pytest tests/test_prompting.py -v` and confirm the tests fail before implementation exists.
- [ ] Implement `build_rag_prompt`.
- [ ] Run the test again and confirm it passes.

### Task 4: CLI Scripts And Example Document

**Files:**
- Create: `ingest.py`
- Create: `ask.py`
- Create: `docs/example.md`
- Create: `README.md`

- [ ] Implement ingestion with `text-embedding-3-small` and persistent Chroma storage.
- [ ] Implement asking with vector search and the OpenAI Responses API.
- [ ] Add a beginner README with setup, ingest, and ask commands.
- [ ] Run unit tests.
- [ ] Optionally run a live end-to-end test after the user configures `OPENAI_API_KEY`.

## Self-Review

This plan covers chunking, loading, prompt formatting, ingestion, retrieval, answering, setup docs, and a sample document. It intentionally keeps framework usage minimal so each RAG step remains visible.
