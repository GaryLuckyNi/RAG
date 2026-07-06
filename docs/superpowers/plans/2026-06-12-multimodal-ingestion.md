# Multimodal Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a readable multimodal ingestion boundary so image files can enter the RAG pipeline through metadata and optional sidecar descriptions.

**Architecture:** Keep parsing separate from indexing. `multimodal.py` owns `DocumentPart` and image/sidecar normalization, `documents.py` converts text documents and multimodal parts into the existing `Document` shape, and `ingest.py` remains mostly unchanged. This phase does not claim visual understanding without a real vision/OCR provider.

**Tech Stack:** Python, `unittest`, existing local file ingestion, Chroma indexing.

---

## Scope

This plan implements Phase 4 only:

- `DocumentPart` abstraction for text and image-description parts.
- Image file discovery for `.png`, `.jpg`, `.jpeg`, `.webp`.
- Optional sidecar descriptions from `<image-name>.txt` or `<image-name>.md`.
- Integration into `load_documents()` so image descriptions become searchable text chunks.
- README and config documentation.

This plan intentionally does not implement:

- OCR.
- Vision model calls.
- PDF parsing.
- Agent multimodal tools.

## File Structure

- Create `rag_app/multimodal.py`
  - Owns `DocumentPart`, supported media suffixes, sidecar lookup, and media text rendering.
- Modify `rag_app/documents.py`
  - Loads normal text documents plus image description parts.
- Modify `rag_app/parsers.py`
  - Exposes media suffixes if useful, without parsing binary media as text.
- Modify `README.md`
  - Documents current multimodal behavior and limitations.
- Add tests:
  - `tests/test_multimodal.py`
  - extend `tests/test_documents.py`

---

### Task 1: Multimodal Part Module

**Files:**
- Create: `rag_app/multimodal.py`
- Test: `tests/test_multimodal.py`

Required behavior:

- `media_suffixes()` returns `{".png", ".jpg", ".jpeg", ".webp"}`.
- `sidecar_candidates(Path("knowledge/chart.png"))` returns `chart.png.txt`, `chart.png.md`, `chart.txt`, `chart.md` in that order.
- `load_image_part(path)` returns `None` when no sidecar exists.
- `load_image_part(path)` returns a `DocumentPart` when a sidecar exists.
- Rendered image text clearly states it is image metadata/description, not direct visual understanding.

---

### Task 2: Document Loader Integration

**Files:**
- Modify: `rag_app/documents.py`
- Test: `tests/test_documents.py`

Required behavior:

- Existing `.md`, `.txt`, `.html`, `.htm` loading remains unchanged.
- Image files with sidecar descriptions are returned as `Document` objects.
- Image files without sidecar descriptions are skipped, so the project does not index empty media metadata as knowledge.
- Returned image document source should be the image path, not the sidecar path.

---

### Task 3: README Documentation

**Files:**
- Modify: `README.md`

Required behavior:

- Update supported knowledge files list to include images with sidecar descriptions.
- Add `rag_app/multimodal.py` to file explanation list.
- Add section `当前多模态方式`.
- Explain that current image support indexes sidecar text, not pixels.
- Explain sidecar naming examples:
  - `diagram.png.txt`
  - `diagram.png.md`
  - `diagram.txt`
  - `diagram.md`

---

### Task 4: Final Verification

Run:

```bash
.venv/bin/python -m unittest tests/test_multimodal.py tests/test_documents.py -v
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall rag_app ingest.py ask.py agent_ask.py eval_retrieval.py eval_answers.py
```

Expected: all pass, no syntax errors.

---

## Self-Review Notes

- The design keeps multimodal parsing independent from vector indexing.
- It avoids false claims about visual model support.
- Sidecar descriptions give a practical production-like bridge until OCR/vision is added.
