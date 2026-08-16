# HTML Governance Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy multi-format `DocumentPart` ingestion path with one production-oriented, pluggable HTML governance pipeline covering cleaning, canonical document trees, deduplication, chunking, quality checks, no-op OSS contracts, and Chroma ingestion.

**Architecture:** `SourceDocument` enters a registry-selected Cleaner and Parser, becomes a deterministic `DocumentTree`, passes exact/near deduplication and quality gates, and produces immutable `ChunkRecord` values. `ingest.py` consumes those records directly; unsupported formats fail explicitly, and all legacy ingestion/parser/chunker compatibility paths are removed after callers migrate.

**Tech Stack:** Python dataclasses and protocols, Trafilatura, lxml, datasketch MinHashLSH, langchain-text-splitters, ChromaDB, unittest/pytest.

---

## File map

New production files:

- `rag_app/governance/models.py`: immutable source, tree, chunk, duplicate, quality, and pipeline result contracts.
- `rag_app/governance/errors.py`: governance-specific exceptions.
- `rag_app/governance/registry.py`: media-type routing for Cleaner and Parser adapters.
- `rag_app/governance/sources.py`: local HTML file acquisition into `SourceDocument`.
- `rag_app/governance/cleaners/base.py`: Cleaner protocol.
- `rag_app/governance/cleaners/trafilatura_html.py`: Trafilatura-backed HTML main-content extraction.
- `rag_app/governance/parsers/base.py`: Parser protocol.
- `rag_app/governance/parsers/html.py`: cleaned XML to canonical `DocumentTree` conversion.
- `rag_app/governance/dedup.py`: SHA-256 exact indexes and datasketch MinHashLSH near-duplicate candidates.
- `rag_app/governance/chunking.py`: heading-aware grouping, table rendering, and third-party long-node splitting.
- `rag_app/governance/quality.py`: retrieval-critical quality validation.
- `rag_app/governance/object_store.py`: OSS upload schema, manifest builder, protocol, and no-op implementation.
- `rag_app/governance/pipeline.py`: the single governance orchestration path.
- `rag_app/governance/__init__.py`: intentional public exports and default HTML pipeline factory.

Modified production files:

- `requirements.txt`: add mature parsing, deduplication, and splitting dependencies.
- `ingest.py`: ingest only governed HTML `ChunkRecord` objects; delete `DocumentPart` helpers.
- `rag_app/metadata.py`: keep retrieval display helper and consume `ChunkRecord` metadata directly.
- `rag_app/api.py`: advertise and accept HTML only; remove preview dependency on the legacy loader.
- `docs/superpowers/specs/2026-08-16-production-document-tree-chunking-design.md`: record the duplicate short-circuit result contract.

Deleted production files after migration:

- `rag_app/document_parts.py`
- `rag_app/chunking.py`
- `rag_app/documents.py`
- `rag_app/parsers.py`
- `rag_app/multimodal.py`
- `rag_app/pdf.py`
- `rag_app/video.py`
- `rag_app/vision.py`

Legacy tests deleted after their replacement behavior is covered:

- `tests/test_document_parts.py`
- `tests/test_chunking.py`
- `tests/test_documents.py`
- `tests/test_multimodal.py`
- `tests/test_parsers.py`
- `tests/test_vision.py`

New tests:

- `tests/__init__.py`
- `tests/governance/factories.py`
- `tests/governance/test_models.py`
- `tests/governance/test_registry.py`
- `tests/governance/test_sources.py`
- `tests/governance/test_html_cleaner.py`
- `tests/governance/test_html_parser.py`
- `tests/governance/test_dedup.py`
- `tests/governance/test_chunking.py`
- `tests/governance/test_object_store.py`
- `tests/governance/test_quality.py`
- `tests/governance/test_pipeline.py`
- `tests/governance/test_docstrings.py`

## Deterministic conventions used by every task

- `document_id = sha256(f"{tenant_id}\0{source_uri}")`.
- `version_id = sha256(raw_content)`.
- Node and chunk IDs are SHA-256 hashes of version-scoped stable inputs, truncated to 24 hexadecimal characters.
- `ChunkRecord.text` is faithful display text; `ChunkRecord.embedding_text` prefixes its heading path.
- Chroma stores `text` as the document and computes embeddings from `embedding_text`.
- The first implementation uses character length because the existing embedding pipeline accepts strings and does not expose the embedding tokenizer.
- All new or modified functions and methods have docstrings. Dataclass fields and generated dataclass methods are excluded from this rule.

### Task 1: Add dependencies and canonical governance contracts

**Files:**
- Modify: `requirements.txt`
- Create: `rag_app/governance/models.py`
- Create: `rag_app/governance/errors.py`
- Create: `tests/__init__.py`
- Create: `tests/governance/__init__.py`
- Create: `tests/governance/factories.py`
- Create: `tests/governance/test_models.py`

- [ ] **Step 1: Write failing deterministic-ID and immutable-model tests**

```python
import unittest

from rag_app.governance.models import NodeType, SourceDocument, build_document_id, build_version_id


class GovernanceModelsTest(unittest.TestCase):
    def test_document_id_is_stable_for_tenant_and_uri(self):
        first = build_document_id("tenant-a", "https://example.test/law/1")
        second = build_document_id("tenant-a", "https://example.test/law/1")
        different_tenant = build_document_id("tenant-b", "https://example.test/law/1")

        self.assertEqual(first, second)
        self.assertNotEqual(first, different_tenant)
        self.assertEqual(len(first), 64)

    def test_version_id_hashes_raw_bytes(self):
        self.assertEqual(build_version_id(b"same"), build_version_id(b"same"))
        self.assertNotEqual(build_version_id(b"same"), build_version_id(b"changed"))

    def test_source_document_is_immutable(self):
        source = SourceDocument(
            source_id="source-1",
            tenant_id="tenant-a",
            source_uri="https://example.test/law/1",
            media_type="text/html",
            content=b"<article>law</article>",
            acquired_at="2026-08-16T00:00:00+00:00",
            metadata={},
        )

        with self.assertRaises(AttributeError):
            source.media_type = "text/plain"

    def test_node_type_contains_only_html_phase_types(self):
        self.assertEqual(
            {node_type.value for node_type in NodeType},
            {"document", "section", "heading", "paragraph", "list", "list_item", "table", "table_row", "code", "quote"},
        )
```

- [ ] **Step 2: Run the model test and verify RED**

Run: `python -m pytest tests/governance/test_models.py -q`

Expected: collection fails with `ModuleNotFoundError: No module named 'rag_app.governance'`.

- [ ] **Step 3: Add dependency bounds and implement the complete contracts**

Append to `requirements.txt`:

```text
trafilatura>=2.0.0
lxml>=5.0.0
datasketch>=1.6.5
langchain-text-splitters>=0.3.0
```

Implement immutable contracts in `models.py` with these exact public names:

```python
from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Literal, TypeAlias

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
MetadataScalar: TypeAlias = str | int | float | bool


class NodeType(str, Enum):
    """Identify the retrieval-relevant semantic role of a canonical node."""

    DOCUMENT = "document"
    SECTION = "section"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    LIST_ITEM = "list_item"
    TABLE = "table"
    TABLE_ROW = "table_row"
    CODE = "code"
    QUOTE = "quote"


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    tenant_id: str
    source_uri: str
    media_type: str
    content: bytes
    acquired_at: str
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceLocator:
    source_uri: str
    dom_path: str


@dataclass(frozen=True)
class CleanedDocument:
    title: str
    plain_text: str
    structured_xml: str
    metadata: dict[str, JsonValue]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentNode:
    node_id: str
    node_type: NodeType
    text: str
    children: tuple["DocumentNode", ...]
    heading_path: tuple[str, ...]
    ordinal: int
    source_locator: SourceLocator | None


@dataclass(frozen=True)
class DocumentTree:
    document_id: str
    version_id: str
    source_uri: str
    title: str
    root: DocumentNode
    metadata: dict[str, JsonValue]
    warnings: tuple[str, ...]
    parser_name: str
    parser_version: str


@dataclass(frozen=True)
class NearDuplicateCandidate:
    version_id: str
    similarity: float


@dataclass(frozen=True)
class DuplicateDecision:
    exact_duplicate_of: str | None
    near_duplicate_candidates: tuple[NearDuplicateCandidate, ...]
    action: Literal["continue", "skip_exact", "review_near_duplicate"]


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    version_id: str
    parent_node_id: str
    source_node_ids: tuple[str, ...]
    text: str
    embedding_text: str
    metadata: dict[str, MetadataScalar]
    previous_chunk_id: str | None
    next_chunk_id: str | None


@dataclass(frozen=True)
class QualityReport:
    status: Literal["passed", "warning", "skipped_duplicate"]
    warnings: tuple[str, ...]
    checked_chunks: int


@dataclass(frozen=True)
class ObjectManifest:
    layer: str
    bucket: str
    object_key: str
    content_type: str
    content_sha256: str
    size_bytes: int


@dataclass(frozen=True)
class GovernanceResult:
    document: DocumentTree | None
    chunks: tuple[ChunkRecord, ...]
    duplicate: DuplicateDecision
    quality: QualityReport
    object_manifests: tuple[ObjectManifest, ...]


def build_document_id(tenant_id: str, source_uri: str) -> str:
    """Build a stable logical document identifier from tenant and source URI."""
    return hashlib.sha256(f"{tenant_id}\0{source_uri}".encode("utf-8")).hexdigest()


def build_version_id(content: bytes) -> str:
    """Build a content-addressed version identifier from original bytes."""
    return hashlib.sha256(content).hexdigest()
```

Define `UnsupportedDocumentFormatError`, `SourceValidationError`, `ContentExtractionError`, and `ChunkQualityError` as focused exception classes with class docstrings in `errors.py`.

Create shared deterministic fixtures in `tests/governance/factories.py` so later tests do not duplicate large trees:

```python
from rag_app.governance.models import (
    ChunkRecord,
    CleanedDocument,
    DocumentNode,
    DocumentTree,
    NodeType,
    SourceDocument,
    SourceLocator,
    build_document_id,
    build_version_id,
)

NOISY_HTML = """
<html><body>
  <header>网站首页</header><nav>导航菜单</nav>
  <article>
    <h1>数据处理规则</h1><p>本规则适用于数据处理活动。</p>
    <h2>安全要求</h2><p>不得泄露个人信息。</p>
    <ul><li>建立访问控制</li><li>记录审计日志</li></ul>
    <table><tr><th>机关</th><th>金额</th></tr><tr><td>市监局</td><td>10万元</td></tr></table>
  </article>
  <aside>相关推荐</aside><footer>版权所有</footer>
</body></html>
"""


def source_for(html: str = NOISY_HTML, source_uri: str = "https://example.test/rule.html") -> SourceDocument:
    """Build a deterministic HTML source fixture."""
    content = html.encode("utf-8")
    return SourceDocument(
        source_id=build_document_id("tenant-a", source_uri),
        tenant_id="tenant-a",
        source_uri=source_uri,
        media_type="text/html",
        content=content,
        acquired_at="2026-08-16T00:00:00+00:00",
        metadata={"source_name": "rule.html"},
    )


def cleaned_fixture() -> CleanedDocument:
    """Build structured XML matching the canonical HTML parser tests."""
    return CleanedDocument(
        title="数据处理规则",
        plain_text="数据处理规则 本规则适用于数据处理活动。 安全要求 不得泄露个人信息。 机关 金额 市监局 10万元",
        structured_xml=(
            '<doc title="数据处理规则"><head rend="h1">数据处理规则</head>'
            '<p>本规则适用于数据处理活动。</p><head rend="h2">安全要求</head>'
            '<p>不得泄露个人信息。</p><list><item>建立访问控制</item><item>记录审计日志</item></list>'
            '<table><row><cell>机关</cell><cell>金额</cell></row>'
            '<row><cell>市监局</cell><cell>10万元</cell></row></table></doc>'
        ),
        metadata={"source_name": "rule.html"},
    )


def flatten(node: DocumentNode) -> tuple[DocumentNode, ...]:
    """Return a node and all descendants in document order."""
    descendants = tuple(child_node for child in node.children for child_node in flatten(child))
    return (node,) + descendants


def node_ids(document: DocumentTree) -> tuple[str, ...]:
    """Return every deterministic node identifier in document order."""
    return tuple(node.node_id for node in flatten(document.root))


def node_fixture(
    node_id: str,
    node_type: NodeType,
    text: str,
    heading_path: tuple[str, ...] = ("数据处理规则",),
    children: tuple[DocumentNode, ...] = (),
    ordinal: int = 1,
) -> DocumentNode:
    """Build a canonical node fixture for chunking tests."""
    return DocumentNode(
        node_id=node_id,
        node_type=node_type,
        text=text,
        children=children,
        heading_path=heading_path,
        ordinal=ordinal,
        source_locator=SourceLocator("https://example.test/rule.html", f"/doc/{ordinal}"),
    )


def tree_fixture(children: tuple[DocumentNode, ...]) -> DocumentTree:
    """Build a deterministic document tree fixture around supplied nodes."""
    source = source_for()
    return DocumentTree(
        document_id=build_document_id(source.tenant_id, source.source_uri),
        version_id=build_version_id(source.content),
        source_uri=source.source_uri,
        title="数据处理规则",
        root=node_fixture("root", NodeType.DOCUMENT, "", (), children, 0),
        metadata={"source_name": "rule.html"},
        warnings=(),
        parser_name="test-html",
        parser_version="1",
    )


def chunk_fixture(text: str = "法条正文", embedding_text: str = "数据处理规则\n\n法条正文") -> ChunkRecord:
    """Build an indexable governed chunk fixture."""
    return ChunkRecord(
        chunk_id="chunk-1",
        document_id="document-1",
        version_id="version-1",
        parent_node_id="section-1",
        source_node_ids=("paragraph-1",),
        text=text,
        embedding_text=embedding_text,
        metadata={
            "source_path": "knowledge/rule.html",
            "source_name": "rule.html",
            "title": "数据处理规则",
            "chunk_index": 1,
            "citation": "rule.html · 数据处理规则 · chunk 1",
            "visibility": "public",
            "doc_type": "knowledge",
            "part_type": "paragraph",
            "source_type": "html",
        },
        previous_chunk_id=None,
        next_chunk_id=None,
    )
```

- [ ] **Step 4: Install dependencies and verify GREEN**

Run: `python -m pip install -r requirements.txt`

Expected: command exits 0 and installs Trafilatura, lxml, datasketch, and langchain-text-splitters.

Run: `python -m pytest tests/governance/test_models.py -q`

Expected: 4 tests pass.

- [ ] **Step 5: Commit the contracts**

```bash
git add requirements.txt rag_app/governance/models.py rag_app/governance/errors.py tests/__init__.py tests/governance/__init__.py tests/governance/factories.py tests/governance/test_models.py
git commit -m "feat: add governance contracts"
```

### Task 2: Add adapter routing and local HTML acquisition

**Files:**
- Create: `rag_app/governance/cleaners/__init__.py`
- Create: `rag_app/governance/cleaners/base.py`
- Create: `rag_app/governance/parsers/__init__.py`
- Create: `rag_app/governance/parsers/base.py`
- Create: `rag_app/governance/registry.py`
- Create: `rag_app/governance/sources.py`
- Create: `tests/governance/test_registry.py`
- Create: `tests/governance/test_sources.py`

- [ ] **Step 1: Write failing tests for exact routing and HTML-only discovery**

```python
import tempfile
import unittest
from pathlib import Path

from rag_app.governance.errors import UnsupportedDocumentFormatError
from rag_app.governance.registry import GovernanceRegistry
from rag_app.governance.sources import load_html_sources


class RegistryTest(unittest.TestCase):
    def test_resolve_returns_registered_adapter_pair(self):
        cleaner = object()
        parser = object()
        registry = GovernanceRegistry()
        registry.register("text/html", cleaner=cleaner, parser=parser)

        resolved = registry.resolve("text/html; charset=utf-8")

        self.assertIs(resolved.cleaner, cleaner)
        self.assertIs(resolved.parser, parser)

    def test_unknown_media_type_fails_explicitly(self):
        with self.assertRaisesRegex(UnsupportedDocumentFormatError, "application/pdf"):
            GovernanceRegistry().resolve("application/pdf")


class HtmlSourcesTest(unittest.TestCase):
    def test_loader_reads_only_html_files_as_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.html").write_bytes(b"<article>A</article>")
            (root / "b.htm").write_bytes(b"<article>B</article>")
            (root / "ignored.md").write_text("# ignored", encoding="utf-8")

            sources = load_html_sources(root, tenant_id="tenant-a", acquired_at="2026-08-16T00:00:00+00:00")

        self.assertEqual([source.source_uri for source in sources], [str(root / "a.html"), str(root / "b.htm")])
        self.assertEqual([source.content for source in sources], [b"<article>A</article>", b"<article>B</article>"])
        self.assertTrue(all(source.media_type == "text/html" for source in sources))
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python -m pytest tests/governance/test_registry.py tests/governance/test_sources.py -q`

Expected: imports fail because registry and source modules do not exist.

- [ ] **Step 3: Implement narrow protocols, normalized routing, and deterministic source loading**

`cleaners/base.py` defines `DocumentCleaner.clean(source) -> CleanedDocument`; `parsers/base.py` defines `DocumentParser.parse(source, cleaned) -> DocumentTree`. Each protocol method contains a complete docstring.

`registry.py` uses one pair per normalized media type:

```python
from dataclasses import dataclass

from rag_app.governance.errors import UnsupportedDocumentFormatError


@dataclass(frozen=True)
class AdapterPair:
    cleaner: object
    parser: object


class GovernanceRegistry:
    """Route a normalized media type to its cleaner and parser adapters."""

    def __init__(self) -> None:
        """Create an empty registry with no implicit format fallbacks."""
        self._adapters: dict[str, AdapterPair] = {}

    def register(self, media_type: str, cleaner: object, parser: object) -> None:
        """Register the sole cleaner/parser pair for a normalized media type."""
        self._adapters[self._normalize(media_type)] = AdapterPair(cleaner=cleaner, parser=parser)

    def resolve(self, media_type: str) -> AdapterPair:
        """Resolve adapters or raise when the media type is not registered."""
        normalized = self._normalize(media_type)
        try:
            return self._adapters[normalized]
        except KeyError as exc:
            raise UnsupportedDocumentFormatError(f"Unsupported document media type: {normalized}") from exc

    @staticmethod
    def _normalize(media_type: str) -> str:
        """Strip parameters and normalize media type casing."""
        return media_type.split(";", 1)[0].strip().lower()
```

`sources.py` validates the directory, scans only `.html` and `.htm`, reads bytes, sets the absolute path as `source_uri`, and derives `source_id` with `build_document_id`. Missing directories return an empty tuple, matching the command-line ingestion behavior without fabricating documents.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python -m pytest tests/governance/test_registry.py tests/governance/test_sources.py -q`

Expected: 4 tests pass.

- [ ] **Step 5: Commit adapter boundaries**

```bash
git add rag_app/governance/cleaners rag_app/governance/parsers rag_app/governance/registry.py rag_app/governance/sources.py tests/governance/test_registry.py tests/governance/test_sources.py
git commit -m "feat: add governance adapter routing"
```

### Task 3: Clean HTML with Trafilatura and parse a canonical tree

**Files:**
- Create: `rag_app/governance/cleaners/trafilatura_html.py`
- Create: `rag_app/governance/parsers/html.py`
- Create: `tests/governance/test_html_cleaner.py`
- Create: `tests/governance/test_html_parser.py`

- [ ] **Step 1: Write failing cleaner tests with real noisy HTML**

Use a fixture containing `header`, `nav`, `aside`, `article`, headings, paragraphs, a list, a table, and `footer`. Assert that the cleaner output contains the article heading and legal body, excludes menu/footer text, has non-empty XML, preserves table cell values, normalizes full-width Unicode with NFKC, and raises `ContentExtractionError` for a script-only page.

```python
import unittest

from rag_app.governance.cleaners.trafilatura_html import TrafilaturaHtmlCleaner
from tests.governance.factories import NOISY_HTML, source_for


class HtmlCleanerTest(unittest.TestCase):
    def test_clean_extracts_article_and_drops_boilerplate(self):
        cleaned = TrafilaturaHtmlCleaner().clean(source_for(NOISY_HTML))

        self.assertIn("数据处理规则", cleaned.plain_text)
        self.assertIn("不得泄露个人信息", cleaned.plain_text)
        self.assertIn("法条", cleaned.plain_text)
        self.assertNotIn("网站首页", cleaned.plain_text)
        self.assertNotIn("版权所有", cleaned.plain_text)
        self.assertTrue(cleaned.structured_xml.startswith("<"))
```

- [ ] **Step 2: Run the cleaner test and verify RED**

Run: `python -m pytest tests/governance/test_html_cleaner.py -q`

Expected: import fails because `TrafilaturaHtmlCleaner` does not exist.

- [ ] **Step 3: Implement the Trafilatura cleaner without site-specific CSS rules**

`TrafilaturaHtmlCleaner.clean` performs only these operations:

1. reject empty bytes;
2. decode using Trafilatura's HTML encoding utilities, with UTF-8 replacement as a safe final decode;
3. call `trafilatura.extract` with `output_format="xml"`, `include_comments=False`, `include_tables=True`, `favor_precision=True`, and `with_metadata=True`;
4. parse returned XML with `lxml.etree`;
5. derive title from XML metadata/heading, plain text from `itertext()`, and source metadata;
6. normalize text using `unicodedata.normalize("NFKC", value)` and whitespace folding only;
7. raise `ContentExtractionError` when no retrieval content remains.

Do not add class-name, tag blacklist, ad keyword, or site-domain heuristics. Every helper receives a docstring.

- [ ] **Step 4: Run cleaner tests and verify GREEN**

Run: `python -m pytest tests/governance/test_html_cleaner.py -q`

Expected: all cleaner tests pass.

- [ ] **Step 5: Write failing parser tests for hierarchy, locators, and stable IDs**

```python
import unittest

from rag_app.governance.models import NodeType
from rag_app.governance.parsers.html import HtmlDocumentParser
from tests.governance.factories import NOISY_HTML, cleaned_fixture, flatten, node_ids, source_for


class HtmlParserTest(unittest.TestCase):
    def test_parse_preserves_heading_path_list_and_table_structure(self):
        document = HtmlDocumentParser().parse(source_for(NOISY_HTML), cleaned_fixture())
        nodes = flatten(document.root)

        paragraph = next(node for node in nodes if node.text == "不得泄露个人信息。")
        table = next(node for node in nodes if node.node_type is NodeType.TABLE)

        self.assertEqual(paragraph.heading_path, ("数据处理规则", "安全要求"))
        self.assertEqual(table.children[0].node_type, NodeType.TABLE_ROW)
        self.assertTrue(paragraph.source_locator.dom_path)
        self.assertEqual(document.parser_name, "trafilatura-html")

    def test_parse_produces_same_node_ids_for_same_version(self):
        first = HtmlDocumentParser().parse(source_for(NOISY_HTML), cleaned_fixture())
        second = HtmlDocumentParser().parse(source_for(NOISY_HTML), cleaned_fixture())

        self.assertEqual(node_ids(first), node_ids(second))
```

- [ ] **Step 6: Run parser tests and verify RED**

Run: `python -m pytest tests/governance/test_html_parser.py -q`

Expected: import fails because `HtmlDocumentParser` does not exist.

- [ ] **Step 7: Implement XML-to-tree conversion**

Map Trafilatura XML tags to the phase-one `NodeType` values. Track heading levels while walking document order, create section nodes for heading boundaries, keep lists and tables as parent nodes with item/row children, and assign `SourceLocator.dom_path` from the XML ancestry/index path. Generate node IDs from `version_id`, node type, DOM path, ordinal, and normalized text hash. Unknown structural wrapper tags recurse into their children; unsupported non-empty leaf tags become paragraphs so legal text is never silently discarded.

- [ ] **Step 8: Run cleaner/parser tests and commit**

Run: `python -m pytest tests/governance/test_html_cleaner.py tests/governance/test_html_parser.py -q`

Expected: all HTML cleaning and parsing tests pass.

```bash
git add rag_app/governance/cleaners/trafilatura_html.py rag_app/governance/parsers/html.py tests/governance/test_html_cleaner.py tests/governance/test_html_parser.py
git commit -m "feat: clean and parse html documents"
```

### Task 4: Add exact and MinHash near-duplicate detection

**Files:**
- Create: `rag_app/governance/dedup.py`
- Create: `tests/governance/test_dedup.py`

- [ ] **Step 1: Write failing tests for raw exact, cleaned exact, and near duplicates**

```python
class DedupIndexTest(unittest.TestCase):
    def test_raw_digest_returns_skip_exact(self):
        index = InMemoryDedupIndex(DedupPolicy())
        index.record("version-a", raw_sha256="raw", cleaned_sha256="clean", cleaned_text="数据处理规则不得泄露信息")

        decision = index.check_raw("raw")

        self.assertEqual(decision.action, "skip_exact")
        self.assertEqual(decision.exact_duplicate_of, "version-a")

    def test_near_duplicate_is_reviewed_not_deleted(self):
        index = InMemoryDedupIndex(DedupPolicy(threshold=0.80, num_perm=128, shingle_size=3))
        index.record("version-a", "raw-a", "clean-a", "个人信息处理者不得泄露个人信息并应采取安全措施")

        decision = index.check_cleaned("clean-b", "个人信息处理者不得泄露个人信息并采取必要安全措施")

        self.assertEqual(decision.action, "review_near_duplicate")
        self.assertEqual(decision.near_duplicate_candidates[0].version_id, "version-a")
        self.assertGreaterEqual(decision.near_duplicate_candidates[0].similarity, 0.80)
```

- [ ] **Step 2: Run and verify RED**

Run: `python -m pytest tests/governance/test_dedup.py -q`

Expected: import fails because `rag_app.governance.dedup` does not exist.

- [ ] **Step 3: Implement datasketch-backed deduplication**

Implement:

```python
@dataclass(frozen=True)
class DedupPolicy:
    threshold: float = 0.90
    num_perm: int = 128
    shingle_size: int = 5


class InMemoryDedupIndex:
    def check_raw(self, raw_sha256: str) -> DuplicateDecision:
        """Return an exact duplicate decision for original content hashes."""

    def check_cleaned(self, cleaned_sha256: str, cleaned_text: str) -> DuplicateDecision:
        """Check cleaned exact hashes, then rank MinHashLSH candidates."""

    def record(
        self,
        version_id: str,
        raw_sha256: str,
        cleaned_sha256: str,
        cleaned_text: str,
    ) -> None:
        """Record exact hashes and a MinHash signature after successful governance."""
```

The implementation uses `datasketch.MinHash` and `MinHashLSH`; business code only creates normalized character shingles and computes SHA-256. Re-score returned LSH keys with `query_minhash.jaccard(stored_minhash)`, filter by policy threshold, sort by descending similarity then version ID, and never delete near duplicates automatically. Validate threshold, permutation count, and shingle size in `DedupPolicy.__post_init__`.

- [ ] **Step 4: Run tests and verify GREEN**

Run: `python -m pytest tests/governance/test_dedup.py -q`

Expected: exact duplicate tests pass and near duplicates return `review_near_duplicate`.

- [ ] **Step 5: Commit deduplication**

```bash
git add rag_app/governance/dedup.py tests/governance/test_dedup.py
git commit -m "feat: add document deduplication"
```

### Task 5: Build structure-aware chunks with third-party overflow splitting

**Files:**
- Create: `rag_app/governance/chunking.py`
- Create: `tests/governance/test_chunking.py`

- [ ] **Step 1: Write failing tests for sections, overflow, tables, and links**

Tests construct small `DocumentTree` values directly and assert:

- adjacent short paragraphs under one heading become one chunk;
- a heading change starts a new chunk;
- a single 1,600-character paragraph becomes multiple chunks through `RecursiveCharacterTextSplitter`;
- normal short nodes are never sent through overlap splitting;
- table rows repeat the table title and each column name, for example `处罚结果；机关: 市监局；金额: 10万元`;
- heading context appears in `embedding_text` but not injected into `text`;
- all chunks have source node IDs, parent ID, citation, sequential `chunk_index`, and correct previous/next links;
- identical trees produce identical chunk IDs.

- [ ] **Step 2: Run and verify RED**

Run: `python -m pytest tests/governance/test_chunking.py -q`

Expected: import fails because `HtmlChunker` does not exist.

- [ ] **Step 3: Implement a narrow chunk policy and chunker**

```python
@dataclass(frozen=True)
class ChunkPolicy:
    chunk_size: int = 800
    chunk_overlap: int = 120
    hard_limit: int = 1600
    separators: tuple[str, ...] = (
        "\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";", "，", ",", " ", "",
    )


class HtmlChunker:
    """Build retrieval chunks from canonical HTML structure."""

    def __init__(self, policy: ChunkPolicy = ChunkPolicy()) -> None:
        """Configure structural packing and a third-party overflow splitter."""
        self._policy = policy
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=policy.chunk_size,
            chunk_overlap=policy.chunk_overlap,
            length_function=len,
            separators=list(policy.separators),
        )

    def build_chunks(self, document: DocumentTree) -> tuple[ChunkRecord, ...]:
        """Build ordered, source-linked chunks from a canonical document tree."""
```

Structural packing owns only grouping decisions. It does not reproduce recursive splitting. Tables are emitted independently: the first row is treated as headers and each later row becomes readable `header: value` text prefixed by the current heading/table caption. After provisional chunks are built, create deterministic IDs, then make a second immutable pass to populate previous/next IDs.

- [ ] **Step 4: Run and verify GREEN**

Run: `python -m pytest tests/governance/test_chunking.py -q`

Expected: all structure, table, splitter, ID, and neighbor-link tests pass.

- [ ] **Step 5: Commit chunking**

```bash
git add rag_app/governance/chunking.py tests/governance/test_chunking.py
git commit -m "feat: add structure aware html chunking"
```

### Task 6: Define OSS requests and retrieval quality gates

**Files:**
- Create: `rag_app/governance/object_store.py`
- Create: `rag_app/governance/quality.py`
- Create: `tests/governance/test_object_store.py`
- Create: `tests/governance/test_quality.py`

- [ ] **Step 1: Write failing OSS schema tests**

Assert that `build_upload_request` calculates `content_sha256` and `size_bytes` from `body`, that raw/normalized/derived keys match the design, that `manifest_from_request` drops the body, and that `NoopObjectStore.upload(request)` returns `None` without I/O.

```python
class NoopObjectStore:
    """Accept upload contracts without performing network I/O."""

    def upload(self, request: ObjectUploadRequest) -> None:
        """Accept a validated upload request while intentionally doing no work."""
        pass
```

- [ ] **Step 2: Run OSS tests and verify RED**

Run: `python -m pytest tests/governance/test_object_store.py -q`

Expected: object-store module import fails.

- [ ] **Step 3: Implement the object-store contract**

`ObjectUploadRequest` contains exactly `schema_version`, `layer`, `bucket`, `object_key`, `tenant_id`, `document_id`, `version_id`, `content_type`, `content_sha256`, `size_bytes`, `body`, and string metadata. `build_upload_request` validates the layer and derives hash/size internally so callers cannot supply inconsistent values. `ObjectStore` is a Protocol. `NoopObjectStore.upload` contains the required literal `pass` body.

- [ ] **Step 4: Run OSS tests and verify GREEN**

Run: `python -m pytest tests/governance/test_object_store.py -q`

Expected: all OSS schema and no-op tests pass.

- [ ] **Step 5: Write failing quality tests**

Assert these exact behaviors:

- blank extracted text raises `ContentExtractionError`;
- extracted text shorter than 100 characters adds `low_content_coverage` but can continue;
- empty chunks, title-only chunks, chunks longer than 1,600 characters, missing source IDs, missing parent IDs, and missing citation raise `ChunkQualityError`;
- valid chunks return `QualityReport(status="passed", checked_chunks=N)`;
- valid short documents return `status="warning"` with the coverage warning.

- [ ] **Step 6: Run quality tests and verify RED**

Run: `python -m pytest tests/governance/test_quality.py -q`

Expected: quality module import fails.

- [ ] **Step 7: Implement quality checks and verify GREEN**

Use this public API:

```python
@dataclass(frozen=True)
class QualityPolicy:
    min_content_chars: int = 100
    hard_chunk_limit: int = 1600


class GovernanceQualityGate:
    """Enforce only checks that determine whether content is safe to index."""

    def __init__(self, policy: QualityPolicy = QualityPolicy()) -> None:
        """Configure minimum content coverage and the absolute chunk limit."""
        self._policy = policy

    def validate_cleaned(self, cleaned: CleanedDocument) -> tuple[str, ...]:
        """Reject missing content and return non-blocking coverage warnings."""

    def validate_chunks(
        self,
        chunks: tuple[ChunkRecord, ...],
        warnings: tuple[str, ...] = (),
    ) -> QualityReport:
        """Reject non-indexable chunks and summarize successful checks."""
```

`validate_cleaned` returns warnings; `validate_chunks` raises on non-indexable output and returns `QualityReport`. A table chunk is additionally required to contain `": "`, proving its row values retain column names.

Run: `python -m pytest tests/governance/test_object_store.py tests/governance/test_quality.py -q`

Expected: all tests pass.

- [ ] **Step 8: Commit OSS and quality components**

```bash
git add rag_app/governance/object_store.py rag_app/governance/quality.py tests/governance/test_object_store.py tests/governance/test_quality.py
git commit -m "feat: add governance storage and quality gates"
```

### Task 7: Orchestrate the single HTML governance pipeline

**Files:**
- Create: `rag_app/governance/pipeline.py`
- Create: `rag_app/governance/__init__.py`
- Create: `tests/governance/test_pipeline.py`

- [ ] **Step 1: Write failing end-to-end pipeline tests**

Cover five real behaviors:

1. a noisy HTML page produces a document tree, chunks, passed/warning quality, and raw/normalized/derived manifests;
2. raw exact duplicate short-circuits before Cleaner, returns `document=None`, empty chunks, `skip_exact`, and `skipped_duplicate` quality;
3. cleaned exact duplicate retains its parsed document but returns empty chunks;
4. near duplicate returns chunks plus `review_near_duplicate` so the caller may index/review it;
5. `application/pdf` raises `UnsupportedDocumentFormatError` before any upload.

Use real Trafilatura, parser, chunker, in-memory dedup index, and no-op object store in the main success test. Use a counting Cleaner only for the raw short-circuit assertion.

- [ ] **Step 2: Run and verify RED**

Run: `python -m pytest tests/governance/test_pipeline.py -q`

Expected: pipeline import fails.

- [ ] **Step 3: Implement orchestration in the specified order**

`DataGovernancePipeline.govern(source)` performs:

```text
validate source -> resolve adapters -> IDs/raw SHA -> raw request/upload/manifest
-> raw exact check -> clean -> validate cleaned -> parse -> cleaned exact/near check
-> chunk unless exact duplicate -> validate chunks -> normalized and derived requests/uploads/manifests
-> record dedup signature only after successful governance -> GovernanceResult
```

Serialize `DocumentTree` as deterministic UTF-8 JSON with sorted keys and serialize chunks as JSONL in chunk order. The pipeline owns small private serialization helpers; do not add a serializer abstraction. Raw exact duplicate returns only the raw manifest. Cleaned exact duplicate emits raw and normalized manifests but no derived chunks object. Near duplicates are recorded and emitted normally with their review decision.

`build_default_html_pipeline()` in `__init__.py` registers only `text/html`, using `TrafilaturaHtmlCleaner`, `HtmlDocumentParser`, `HtmlChunker`, `InMemoryDedupIndex`, `GovernanceQualityGate`, and `NoopObjectStore`.

- [ ] **Step 4: Run all governance tests and verify GREEN**

Run: `python -m pytest tests/governance -q`

Expected: every governance component and end-to-end test passes.

- [ ] **Step 5: Commit the pipeline**

```bash
git add rag_app/governance/__init__.py rag_app/governance/pipeline.py tests/governance/test_pipeline.py
git commit -m "feat: orchestrate html governance pipeline"
```

### Task 8: Migrate Chroma ingestion and metadata to `ChunkRecord`

**Files:**
- Modify: `ingest.py`
- Modify: `rag_app/metadata.py`
- Modify: `tests/test_ingest.py`
- Modify: `tests/test_metadata.py`

- [ ] **Step 1: Replace legacy ingestion tests with failing governed-record tests**

Delete assertions for `chunks_for_document`, `chunks_for_part`, `DocumentPart`, and Markdown/PDF behavior. Add tests that assert:

- `index_record_from_chunk` uses `chunk.text` as the Chroma document and `chunk.embedding_text` as embedding input;
- exact duplicate results create no index records;
- metadata is taken directly from `ChunkRecord.metadata` with no legacy builder;
- manifest input uses the governed source URI, original version ID, chunk count, and `INDEX_VERSION="html-governance-v1"`;
- existing graph source selection and graph write lifecycle still behave as before, but graph fixtures use `ChunkRecord` metadata.

```python
import unittest

from ingest import index_record_from_chunk
from tests.governance.factories import chunk_fixture


class GovernedIngestTest(unittest.TestCase):
    def test_index_record_uses_embedding_text_without_polluting_display_text(self):
        chunk = chunk_fixture(text="法条正文", embedding_text="数据处理规则 > 安全要求\n\n法条正文")

        record = index_record_from_chunk(chunk)

        self.assertEqual(record["document"], "法条正文")
        self.assertEqual(record["embedding_text"], "数据处理规则 > 安全要求\n\n法条正文")
        self.assertEqual(record["metadata"]["citation"], "rule.html · 数据处理规则 · chunk 1")
```

- [ ] **Step 2: Run focused migration tests and verify RED**

Run: `python -m pytest tests/test_ingest.py tests/test_metadata.py -q`

Expected: failures reference removed wished-for APIs such as `index_record_from_chunk`.

- [ ] **Step 3: Refactor ingestion directly onto governance results**

In `ingest.py`:

- replace old imports with `build_default_html_pipeline`, `load_html_sources`, and `ChunkRecord`;
- set `INDEX_VERSION = "html-governance-v1"`;
- build one pipeline per run so its in-memory dedup index sees the whole batch;
- error with `No .html or .htm documents found in knowledge/.` when discovery is empty;
- call `pipeline.govern(source)` once per source;
- ignore `skip_exact` results for indexing, but retain them in reporting;
- build Chroma records directly from chunks;
- call `embed_texts` with `embedding_text`, while `collection.add(documents=...)` receives faithful `text`;
- preserve incremental deletion, manifest, graph-store setup/close, and missing-source recovery;
- add docstrings to every function touched in this file.

In `rag_app/metadata.py`, delete `title_from_markdown`, `build_chunk_metadata`, and `build_part_chunk_metadata`. Keep `readable_source` and add only:

```python
def metadata_from_chunk(chunk: ChunkRecord) -> dict[str, str | int | float | bool]:
    """Return a detached Chroma-safe metadata mapping from a governed chunk."""
    return dict(chunk.metadata)
```

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `python -m pytest tests/test_ingest.py tests/test_metadata.py tests/test_index_manifest.py tests/test_chroma_helpers.py -q`

Expected: migration and unaffected manifest/retrieval metadata tests pass.

- [ ] **Step 5: Commit ingestion migration**

```bash
git add ingest.py rag_app/metadata.py tests/test_ingest.py tests/test_metadata.py
git commit -m "refactor: ingest governed html chunks"
```

### Task 9: Remove legacy format paths and align the document API

**Files:**
- Modify: `rag_app/api.py`
- Modify: `tests/test_api.py`
- Delete: `rag_app/document_parts.py`
- Delete: `rag_app/chunking.py`
- Delete: `rag_app/documents.py`
- Delete: `rag_app/parsers.py`
- Delete: `rag_app/multimodal.py`
- Delete: `rag_app/pdf.py`
- Delete: `rag_app/video.py`
- Delete: `rag_app/vision.py`
- Delete: `tests/test_document_parts.py`
- Delete: `tests/test_chunking.py`
- Delete: `tests/test_documents.py`
- Delete: `tests/test_multimodal.py`
- Delete: `tests/test_parsers.py`
- Delete: `tests/test_vision.py`

- [ ] **Step 1: Write failing API tests for the new format boundary**

Update document API tests so `.html` and `.htm` uploads succeed, while `.md`, `.txt`, `.pdf`, image, and video uploads return HTTP 400 with `Only HTML documents are supported.` Assert list/preview/delete operate on HTML paths and preview returns raw UTF-8 HTML. Remove mocks of `load_documents` and all image/PDF/video document-type assertions.

- [ ] **Step 2: Run API tests and verify RED**

Run: `python -m pytest tests/test_api.py -q`

Expected: non-HTML upload tests fail because the current API still accepts legacy suffixes.

- [ ] **Step 3: Restrict API helpers to HTML and remove legacy imports**

Set `SUPPORTED_UPLOAD_SUFFIXES = {".html", ".htm"}`, make `_document_type` return only `"html"`, make `_document_preview_content` read UTF-8 text directly, and use the explicit error text from the tests. Remove imports from `documents`, `multimodal`, `pdf`, and `video`. Add or update helper docstrings for each touched function.

- [ ] **Step 4: Delete legacy production and test files**

Delete the exact files listed in this task. Do not create aliases, forwarding imports, deprecation warnings, or compatibility wrappers.

- [ ] **Step 5: Prove no old path remains**

Run:

```bash
rg -n "DocumentPart|load_document_parts|load_structured_text_parts|render_document_part_text|chunk_document_part_text|markdown_chunk_text|build_part_chunk_metadata|load_documents|_HTMLStructuredExtractor" . --glob '*.py'
```

Expected: no matches and exit code 1.

Run:

```bash
python -m pytest tests/test_api.py tests/test_ingest.py tests/test_metadata.py tests/governance -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit the destructive refactor**

```bash
git add rag_app/api.py tests/test_api.py
git add -u rag_app tests
git commit -m "refactor: remove legacy document ingestion"
```

Before committing, inspect `git diff --cached --name-status` and confirm no user-owned Eval files are staged.

### Task 10: Enforce docstrings and run full verification

**Files:**
- Create: `tests/governance/test_docstrings.py`
- Modify only if verification exposes a governance regression: files created or migrated in Tasks 1-9

- [ ] **Step 1: Write the docstring enforcement test and verify it fails if a method lacks documentation**

```python
import importlib
import inspect
import unittest


MODULES = (
    "rag_app.governance.models",
    "rag_app.governance.registry",
    "rag_app.governance.sources",
    "rag_app.governance.dedup",
    "rag_app.governance.chunking",
    "rag_app.governance.quality",
    "rag_app.governance.object_store",
    "rag_app.governance.pipeline",
    "rag_app.governance.cleaners.trafilatura_html",
    "rag_app.governance.parsers.html",
)


class GovernanceDocstringsTest(unittest.TestCase):
    def test_defined_functions_and_methods_have_docstrings(self):
        missing = []
        for module_name in MODULES:
            module = importlib.import_module(module_name)
            for name, value in inspect.getmembers(module):
                if inspect.isfunction(value) and value.__module__ == module_name and not inspect.getdoc(value):
                    missing.append(f"{module_name}.{name}")
                if inspect.isclass(value) and value.__module__ == module_name:
                    for method_name, method in inspect.getmembers(value, inspect.isfunction):
                        if method.__module__ == module_name and not inspect.getdoc(method):
                            missing.append(f"{module_name}.{value.__name__}.{method_name}")
        self.assertEqual(missing, [])
```

Temporarily remove one new method docstring, run the test, and confirm the missing fully qualified name appears. Restore the docstring immediately; this is a test-validation action, not a production change.

- [ ] **Step 2: Run the docstring test and governance suite**

Run: `python -m pytest tests/governance -q`

Expected: all governance tests pass, including the restored docstring check.

- [ ] **Step 3: Verify imports, source cleanliness, and the entire suite**

Run: `python -m compileall -q rag_app ingest.py`

Expected: exit code 0.

Run: `git diff --check`

Expected: no whitespace errors.

Run: `python -m pytest -q`

Expected: the complete remaining test suite passes. Existing user-owned Eval changes are tested as they stand but are not modified unless they fail solely because a removed governance symbol was imported.

Run:

```bash
rg -n "TODO|TBD|NotImplementedError" rag_app/governance ingest.py
```

Expected: no matches. `NoopObjectStore.upload` is the only deliberate empty operation and contains `pass`.

- [ ] **Step 4: Commit verification coverage**

```bash
git add tests/governance/test_docstrings.py
git commit -m "test: enforce governance documentation contracts"
```

## Final acceptance checklist

- [ ] Only HTML is registered and accepted; other formats fail explicitly.
- [ ] Trafilatura performs HTML main-content extraction with no site-specific CSS cleanup rules.
- [ ] Every accepted HTML document becomes a deterministic canonical tree before chunking.
- [ ] SHA-256 exact deduplication and datasketch MinHashLSH near-duplicate review are operational.
- [ ] Structure-aware chunks preserve headings, citations, table column names, source nodes, and neighbors.
- [ ] RecursiveCharacterTextSplitter is used only for oversized semantic nodes.
- [ ] Raw, normalized, and derived OSS request schemas are generated; upload remains a literal no-op.
- [ ] Chroma embeds `embedding_text` while displaying/storing faithful `text`.
- [ ] The old `DocumentPart` and custom chunking paths are deleted without compatibility wrappers.
- [ ] User-owned Eval work remains unstaged and unchanged by this refactor.
- [ ] All remaining tests, compile checks, docstring checks, and static legacy-symbol searches pass.
