# 可插拔文档治理框架与 HTML 生产链路设计

日期：2026-08-16

## 目标

本轮只完成两件事：

1. 建立稳定的统一文档治理框架，使 Markdown、PDF、DOCX、XLSX 等格式后续可以通过独立 Parser Adapter 随时接入。
2. 把 HTML 格式做成可运行的生产示范链路，包括原文接收、OSS 契约、主内容去噪、结构化、去重、切块、质检和输出。

代码以可读性为硬性要求：本轮新增或修改的每个方法都必须有 docstring，说明用途、输入、输出以及重要异常或副作用。

## 范围约束

- 本轮只注册 HTML Parser，不实现 Markdown、PDF、DOCX、XLSX 的生产 Parser。
- 未注册格式返回明确的 `UnsupportedDocumentFormatError`，不静默产生空文档。
- OSS 只定义 Schema 和端口，`NoopObjectStore.upload()` 方法保留 docstring 后使用 `pass`，不连接任何真实对象存储。
- 不在本轮引入任务队列、分布式锁、租户计费、审批界面、Milvus 或 Elasticsearch。
- 不实现真实 URL 爬取。管线接收已获取的 HTML 字符串和来源 metadata，网络采集后续作为独立 Connector 接入。

## 为什么选择这个实现方式

### HTML 去噪：Trafilatura

主实现使用 Trafilatura，不自己编写“删除 nav/footer/class=ad”等网站规则。Trafilatura 负责主正文、标题、列表、表格和元数据提取，以结构化 XML/LXML 形式交给后续步骤。

BoilerPy3 保留为未来可选 Cleaner Adapter，不作为默认实现。原因是其 `ArticleExtractor` 更偏向新闻/文章页，而本系统需要同时保留法律文档中的标题、列表和表格结构。

### 近似去重：datasketch

- 原始文档和清洗正文先用 SHA-256 做精确去重。
- 清洗正文使用 `datasketch.MinHash` 和 `MinHashLSH` 做近似候选检索，不自己实现 MinHash/LSH。
- 第一版索引是进程内存实现，同时通过 `DedupIndex` 端口隔离；未来可替换为 Redis 或持久化存储。

### 超长节点切分：langchain-text-splitters

HTML 标题和段落边界来自结构化文档树。只有当单个语义节点超长时，才使用 `RecursiveCharacterTextSplitter`，并配置适合中文的句号、逗号、换行等分隔符。业务代码只负责组合结构节点和调用分割器，不重新实现递归文本切分算法。

## 包结构

```text
rag_app/governance/
  __init__.py
  models.py                 统一输入、DocumentTree、Chunk 和结果模型
  registry.py               Parser/Cleaner 注册与格式路由
  pipeline.py               数据治理编排
  object_store.py           OSS Schema、端口与 Noop 实现
  dedup.py                  SHA-256 + datasketch MinHashLSH
  chunking.py               结构组合 + 第三方长文切分
  quality.py                影响检索的最小质量门禁
  parsers/
    __init__.py
    base.py                 DocumentParser 协议
    html.py                 本轮唯一完整 Parser
  cleaners/
    __init__.py
    base.py                 DocumentCleaner 协议
    trafilatura_html.py     Trafilatura HTML 去噪实现
```

后续接入 PDF 时只需新增 `parsers/pdf.py` 并在 registry 注册，不修改 pipeline、dedup、chunking 和 object store 契约。

## 统一接口

### 源文档

```python
@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    tenant_id: str
    source_uri: str
    media_type: str
    content: bytes
    acquired_at: str
    metadata: dict[str, JsonValue]
```

HTML 使用 `text/html` media type，编码由 HTML Parser 处理，不要求上游强制转换成 UTF-8 字符串。

### Parser Adapter

```python
class DocumentParser(Protocol):
    def supports(self, media_type: str) -> bool:
        """Return whether this parser accepts the supplied media type."""

    def parse(self, source: SourceDocument, cleaned: CleanedDocument) -> DocumentTree:
        """Convert cleaned content into the canonical document tree."""
```

### Cleaner Adapter

```python
class DocumentCleaner(Protocol):
    def clean(self, source: SourceDocument) -> CleanedDocument:
        """Extract retrieval-relevant content and metadata from the source."""
```

### 管线结果

```python
@dataclass(frozen=True)
class GovernanceResult:
    document: DocumentTree
    chunks: tuple[ChunkRecord, ...]
    duplicate: DuplicateDecision
    quality: QualityReport
    object_manifests: tuple[ObjectManifest, ...]
```

## HTML 治理流水线

```text
SourceDocument
→ 校验 media type / 大小 / 空内容
→ 计算原始 SHA-256 与 version_id
→ 构建 raw OSS 上传 Schema，调用 NoopObjectStore.upload()
→ 原始内容精确去重
→ Trafilatura 抽取主内容、标题、段落、列表、表格与元数据
→ 将 Trafilatura LXML body 转换为 DocumentTree
→ 清洗正文 SHA-256 精确去重
→ datasketch MinHashLSH 近似去重
→ 按 heading/paragraph/list/table 节点组合 Chunk
→ 超长节点交给 RecursiveCharacterTextSplitter
→ Chunk 质量检查
→ 构建 normalized/chunks OSS Schema，调用 NoopObjectStore.upload()
→ GovernanceResult
```

若原始内容已精确重复，管线返回 duplicate 决策，可以跳过后续解析和切块。若只是近似重复，第一版不自动删除，仅在 `DuplicateDecision` 中记录候选、相似度和建议行为，避免误删仅有少量差异的法律文本。

## DocumentTree 最小模型

```python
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
class DocumentNode:
    node_id: str
    node_type: NodeType
    text: str
    children: tuple["DocumentNode", ...]
    heading_path: tuple[str, ...]
    ordinal: int
    source_locator: SourceLocator | None
```

本轮 HTML `NodeType` 只实现：

- `document`
- `section`
- `heading`
- `paragraph`
- `list`
- `list_item`
- `table`
- `table_row`
- `code`
- `quote`

不为未实现格式预先建造大量节点类型。`SourceLocator` 本轮只保留 DOM path 和原始 URL；PDF 接入时再增加 page/bbox。

## HTML 去噪策略

Trafilatura 配置为：

- 排除评论。
- 保留表格。
- 保留标题、段落、列表和引用结构。
- 输出 LXML/XML 结构，不只输出纯文本。
- 默认使用 precision 倾向，同时在提取结果过短时记录 `low_content_coverage` warning，不自己叠加数十条 CSS 去噪规则。

业务代码只做必要的无损标准化：Unicode NFKC、换行归一、连续空白折叠。不删除“不得”、“除外”等业务词，不自己判定哪个 CSS class 是广告。

## 去重策略

```python
@dataclass(frozen=True)
class DuplicateDecision:
    exact_duplicate_of: str | None
    near_duplicate_candidates: tuple[NearDuplicateCandidate, ...]
    action: Literal["continue", "skip_exact", "review_near_duplicate"]
```

- Raw SHA-256 相同：`skip_exact`。
- Cleaned SHA-256 相同：`skip_exact`，即使 HTML 模板不同但正文完全一致。
- MinHashLSH 默认阈值 0.90，`num_perm=128`；只返回候选，再用 MinHash Jaccard 估计分数排序。
- 近似重复不自动删除，默认 `review_near_duplicate`。

阈值放在 `DedupPolicy`中，可通过 Eval 调整，不散落在方法内。

## 切块策略

`HtmlChunker` 只做三件事：

1. 按标题路径聚合相邻段落、列表和引用。
2. 表格保留独立 Chunk，行文本必须重复列名。
3. 超长内容调用 `RecursiveCharacterTextSplitter`。

第一版参数：

- `chunk_size=800` 字符，与仓库现有字符长度契约保持一致。
- `chunk_overlap=120` 字符，只用于超长连续正文。
- 分隔符顺序：双换行、换行、中英文句号、问号、感叹号、逗号、空格、空字符。
- 标题路径只加入 `embedding_text`，展示字段 `text` 保留忠实正文。

```python
@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    version_id: str
    parent_node_id: str
    source_node_ids: tuple[str, ...]
    text: str
    embedding_text: str
    metadata: dict[str, JsonValue]
    previous_chunk_id: str | None
    next_chunk_id: str | None
```

## OSS 上传 Schema

每次调用 OSS 端口传入一个 `ObjectUploadRequest`：

```python
@dataclass(frozen=True)
class ObjectUploadRequest:
    schema_version: str
    layer: Literal["raw", "normalized", "derived"]
    bucket: str
    object_key: str
    tenant_id: str
    document_id: str
    version_id: str
    content_type: str
    content_sha256: str
    size_bytes: int
    body: bytes
    metadata: dict[str, str]
```

三类请求：

| layer | object_key | body |
|---|---|---|
| raw | `raw/{tenant}/{document}/{version}/original.html` | 原始 HTML bytes |
| normalized | `normalized/{tenant}/{document}/{version}/document_tree.json` | DocumentTree JSON bytes |
| derived | `derived/{tenant}/{document}/{version}/chunks.jsonl` | ChunkRecord JSONL bytes |

返回的 `ObjectManifest` 不含 body，用于审计和管线结果：

```python
@dataclass(frozen=True)
class ObjectManifest:
    layer: str
    bucket: str
    object_key: str
    content_type: str
    content_sha256: str
    size_bytes: int
```

OSS 端口与占位实现：

```python
class ObjectStore(Protocol):
    def upload(self, request: ObjectUploadRequest) -> None:
        """Persist an object described by the upload request."""

class NoopObjectStore:
    def upload(self, request: ObjectUploadRequest) -> None:
        """Accept an upload request without performing network I/O."""
        pass
```

Pipeline 仍构建完整 request 和 manifest，因此未来接入 S3、MinIO 或阿里云 OSS 时只需替换 `ObjectStore` 实现。

## 最小质量门禁

只实现会直接影响检索的检查：

- Trafilatura 未提取到正文：失败，不生成 Chunk。
- 清洗正文过短：产生 `low_content_coverage` warning。
- Chunk 为空、只有标题或超过硬上限：失败。
- Chunk 缺失 `source_node_ids`、`parent_node_id` 或 citation：失败。
- 表格行 Chunk 缺列名：失败。
- 近似重复：warning，不自动删除。

病毒检测、PII 识别、审批工作流、数据保留、真实隔离队列等方法暂不实现，也不为此提前建立空模块。

## 方法注释标准

所有本轮方法使用统一 docstring 风格：

```python
def build_chunks(document: DocumentTree) -> tuple[ChunkRecord, ...]:
    """Build retrieval chunks from a canonical document tree.

    Args:
        document: Parsed document with stable node identifiers and heading paths.

    Returns:
        Ordered immutable chunk records linked to their source and neighbor nodes.

    Raises:
        ChunkQualityError: If a generated chunk cannot satisfy index requirements.
    """
```

简单的 property 或 dataclass 字段不写冗余注释；每个函数和方法必须有 docstring。

## 兼容策略

- 现有 `DocumentPart`、`load_document_parts()`、`chunk_document_part_text()` 和检索 API 不删除。
- 新 HTML 治理链路以独立 API 运行，不立即替换 `ingest.py` 全部格式处理。
- 为 HTML 提供从 `GovernanceResult` 投影到旧 Chroma 输入的转换函数，便于后续逐步迁移。
- 不修改用户当前未提交的 Eval 文件和相关代码。

## 测试

### 框架契约

- Registry 只路由已注册 media type。
- 未知格式明确报错。
- 替换 Cleaner、Parser、DedupIndex 和 ObjectStore 不需要修改 Pipeline。
- 相同输入产生相同 document/version/node/chunk ID。

### HTML

- 带 header/nav/aside/footer 的 HTML 只保留主内容。
- heading、paragraph、list、quote、table 生成正确 DocumentTree。
- 标题路径进入 `embedding_text`。
- 超长段落由第三方 splitter 分割，普通短段不被拆开。
- 表格行块包含表名和列名。
- Trafilatura 无正文结果时不索引空内容。

### 去重与 OSS

- Raw/Cleaned SHA-256 精确重复可跳过。
- MinHashLSH 返回近似候选但不删除法律文本。
- Noop OSS 不产生网络 I/O，但 Pipeline 返回 raw/normalized/derived 三份 manifest。
- ObjectUploadRequest 的哈希、大小、content type 和 object key 与 body 一致。

### 回归

- 现有测试套件全部通过。
- 新增代码中所有函数/方法都有非空 docstring，并用自动测试检查。

## 验收标准

1. 新格式能通过新增 Parser Adapter 和一行 Registry 注册接入，无需改动治理 Pipeline。
2. HTML 使用 Trafilatura 完成主内容去噪和结构提取，不依赖自建网站特定 CSS 规则。
3. 精确去重、MinHash 近似去重、结构切块和质量门禁均有可运行实现。
4. OSS 上传实现为明确的 `pass`，但 Schema、object key、哈希、manifest 和测试完整。
5. 新增/修改方法全部有方法级 docstring。
6. 旧公开函数和现有测试保持兼容。
