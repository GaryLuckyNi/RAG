# 生产级 DocumentTree 与多格式切块设计

日期：2026-08-16

## 目标

将当前以 `DocumentPart + 纯文本切分` 为主的摄取链路升级为生产级文档模型：先把 Markdown、HTML、PDF、表格等输入转换为统一的结构化中间表示，再依据节点类型生成可检索子 Chunk、父节点和可审计引用信息。

本设计首先覆盖仓库已支持的 Markdown、HTML、纯文本、PDF、表格、代码、图片和视频字幕，并通过 Parser Adapter 接口允许后续增加 DOCX、XLSX 和专用 OCR/版面解析器，而不修改切块与索引核心。

## 非目标

- 本轮不将 Chroma 替换为 Milvus，不引入 Elasticsearch 双写。
- 本轮不实现通用 OCR 模型或商业 PDF Parser，但会定义可替换的版面解析接口和低质量拒绝行为。
- 本轮不保证任意未知二进制格式都能解析；未支持格式必须明确报错或进入隔离队列，不得静默产生空索引。
- 本轮不用 LLM 决定基础文档层级；主链路必须确定性、可重现。

## 现状与问题

当前链路已经具备以下基础：

- `DocumentPart` 能区分 text、pdf_page、table、code、image 和 video_transcript。
- Markdown 能按标题分段，普通文本能按段落、句子和字符递归切分。
- Markdown/HTML 中的表格和代码能从正文中分离。
- PDF 能保留页码。

但有四个核心缺口：

1. HTML 标题层级被压平为普通文本，无法稳定继承章节路径。
2. PDF 以页为内容边界，跨页法条、列表或表格无法重建。
3. 表格整块入库，大表中的单行事实难以精确命中。
4. Chunk 没有稳定 `parent_id`、`source_node_ids`、相邻关系、结构置信度和质量标记。

## 备选方案

### 方案 A：继续扩展扁平 `DocumentPart`

在 `DocumentPart.metadata` 中增加 heading path、parent ID 和页码，尽量不改动现有链路。

优点是改动小。问题是表格行、脚注引用、跨页条款和相邻关系会继续堆在无类型的 metadata 中，很快形成难以验证的隐式协议。不适合作为生产级长期模型。

### 方案 B：完全使用第三方通用文档框架

把解析、节点和切块都交给外部库。

优点是格式覆盖快。问题是数据结构、版本兼容、法律条款规则和引用定位受外部库限制；更换 Parser 可能使全部 Chunk ID 漂移。

### 方案 C：自有统一模型 + 可替换 Parser Adapter（采用）

系统自己定义稳定的 `DocumentTree`、`DocumentNode`、`SourceSpan` 和 `ChunkRecord`；Markdown、HTML、PDF 等 Parser 只负责转换到该模型。底层可以使用内置解析器、pypdf、OCR 服务或商业 Parser，但不影响上层切块、质检和索引契约。

这是推荐方案：将外部 Parser 视为可替换基础设施，将统一文档模型视为 RAG 系统的内部产品契约。

## 核心数据模型

### DocumentTree

`DocumentTree` 是一棵主包含树加一组非层级关系。“章节包含段落”使用树表示，“段落引用脚注”、“新版本取代旧版本”等关系使用 `relations` 表示，不强行塞进树。

```python
@dataclass(frozen=True)
class DocumentTree:
    document_id: str
    version_id: str
    source_path: str
    root: DocumentNode
    metadata: dict[str, JsonValue]
    relations: tuple[NodeRelation, ...]
    warnings: tuple[ParseWarning, ...]
    parser_name: str
    parser_version: str
```

### DocumentNode

```python
@dataclass(frozen=True)
class DocumentNode:
    node_id: str
    node_type: NodeType
    text: str
    children: tuple["DocumentNode", ...]
    metadata: dict[str, JsonValue]
    source_span: SourceSpan | None
    ordinal: int
    confidence: float
```

`NodeType` 至少包含：

- `document`、`section`、`heading`、`legal_article`、`paragraph`
- `list`、`list_item`
- `table`、`table_row`、`table_cell`
- `code`、`image`、`caption`、`footnote`
- `page`、`text_region`、`video_segment`

`confidence` 表示当前节点的结构识别可信度，不是检索相关性分数。确定性 Markdown 标题可以为 `1.0`；从 PDF 字号和坐标推断的标题应低于 `1.0`。

### SourceSpan

`SourceSpan` 用来回到原文，所有字段均为可选，但不得伪造：

```python
@dataclass(frozen=True)
class SourceSpan:
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    dom_path: str | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
```

### ChunkRecord

Chunk 同时保留忠实原文和面向 Embedding 的上下文文本：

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
    token_count: int
    metadata: dict[str, JsonValue]
    previous_chunk_id: str | None
    next_chunk_id: str | None
    chunker_version: str
    quality_flags: tuple[str, ...]
```

`text` 用于展示和引用，不添加虚构内容。`embedding_text` 可以增加文档标题、章节路径、时间和类型等上下文前缀。二者分离可避免引用时把系统补入的标题当成原文。

## 处理管线

```text
识别 MIME 与格式
→ 选择 Parser Adapter
→ 生成 DocumentTree
→ 树结构与源位置校验
→ 清理重复页眉/页脚与空节点
→ 法律条款/跨页结构归并
→ 按节点类型切块
→ 生成父子和相邻关系
→ Chunk 质量门禁
→ 转换为现有 Chroma/Graph 索引输入
```

整条链路必须是确定性的：相同原文、Parser 版本和 Chunker 版本必须产生相同节点顺序和 Chunk ID。

## 各格式解析规则

### Markdown

- 解析 ATX 标题 `#`～`######`，通过标题级别维护节点栈。
- 段落、列表、表格、代码块、引用和图片形成独立类型节点。
- YAML/front matter 作为文档 metadata，不混入正文。
- 没有标题的内容直接挂在根节点下，不伪造“默认章节”。

### HTML

- 保留 `article`、`main`、heading、paragraph、list、table、pre/code、figure/figcaption 的语义。
- 忽略 script、style、template、noscript；对 header、nav、aside、footer 提供可配置去噪规则。
- 标题层级使用 `h1`～`h6` 组树，保留 DOM path 用于回溯。
- 表格保留表头、行、单元格；`rowspan/colspan` 归一化后记录质量标志。
- 如果页面无主内容标记，使用可重现的文本密度规则，并将推断结果标记为低于 `1.0` 的置信度。

### PDF

- 根节点下始终保留 page 节点，但 page 不是最终语义切块边界。
- 版面解析接口输出带 page、bbox、reading order、font hints 的 text/table/image region。
- 当前 pypdf 纯文本提取作为低保真 fallback，输出 `layout_unavailable` 警告；不伪造 bbox。
- 连续多页顶部/底部高频重复行可标记为页眉/页脚，必须设置最小出现页面数与比例，防止删除真实条款。
- 法律条款识别使用确定性标记模式，如“第十二条”、“（一）”、“1.”；条款可跨页归并，同时保留 `page_start/page_end`。
- 空文本扫描页输出 `ocr_required` 警告。没有 OCR 结果时，文档不得被标记为完整发布。

### 表格

表格是一类节点，不是一种文件扩展名。Markdown、HTML、PDF 和未来 XLSX Parser 都输出同一种 table/row/cell 模型。

- 小表（默认不超过 20 行且不超过 Chunk Token 上限）生成一个整表块和行块。
- 大表生成表级概览、默认 5～10 行的行组块，并按需生成单行块。
- 每个行块必须重复表名与列名，例如“数据类型：访问日志；保留期限：180 天”，不只存值。
- 不跨行硬切；超长单元格以当前行为父节点再按段落/句子生成子块。

### 纯文本、代码、图片和字幕

- 纯文本生成浅层树：Document → Paragraph；法律条款特征明确时可转换为 legal_article。
- 代码节点优先按函数/类边界；没有语法解析器时保留代码块，超长时再按行切分。
- 图片节点保留 alt text、图注、周边文本和可选视觉描述；引用嵌入文档作为 relation，不复制成无来源段落。
- 字幕以时间段为源节点，可按连续主题组合，必须保留开始/结束时间。

## 切块策略

### 统一原则

1. 先按语义节点切，再用长度限制继续分裂。
2. 分裂优先级为：子标题 → 条/款/项 → 列表项 → 段落 → 句子 → Token 硬切。
3. 不跨章节、法律条款、表格行或代码块边界做机械 overlap。
4. 只对超长连续叙述文本使用默认 10%～15% overlap，overlap 必须从句子或词边界取得，不得从任意字符中间截取。
5. 标题路径写入 `embedding_text`，不重复写入忠实原文 `text`。

### 默认参数

仓库现阶段无统一 tokenizer 依赖，因此第一版使用可注入 `TokenCounter` 接口：默认使用确定性估算器，Embedding 模型加载后可注入真实 tokenizer。

- 子 Chunk 目标：384 tokens。
- 子 Chunk 上限：512 tokens。
- 父节点上下文最大：1,500 tokens。
- 连续叙述 overlap：64 tokens。
- 过短阈值：40 tokens；同一父节点下的过短普通段落可合并。
- 表格小表阈值：20 行。
- 表格行组：目标 8 行，同时受 512 tokens 上限约束。

所有参数集中于可版本化的 `ChunkingPolicy`，不分散为环境变量或模块常量。

### 父子与相邻关系

- 子 Chunk 参与 Embedding 和主检索。
- 父节点原文保存在文档存储或索引 metadata 中，不必默认参与向量检索。
- 命中子 Chunk 后，检索层可按意图补充父节点或 `previous_chunk_id/next_chunk_id`。
- 补充相邻块仍受权限、版本、相关性和上下文 Token 预算约束，不得无条件扩展整章。

## ID 与版本规则

- `document_id` 由租户、数据源和稳定外部文档键生成；本地文件 fallback 使用规范化相对路径。
- `version_id` 使用原始内容 SHA-256，或受信任来源版本号加内容哈希。
- `node_id` 由 `document_id + version_id + logical_path + ordinal + normalized_content_hash` 生成。
- `chunk_id` 由 `document_id + version_id + parent_node_id + source_node_ids + chunker_version` 生成。
- Parser 或 Chunker 策略变更必须更新版本，触发可审计的重建，不与旧版本向量混用。

## 质量门禁与错误处理

### Parse 门禁

- 根节点、document_id、version_id 必须存在。
- node_id 唯一，ordinal 在同一父节点下严格递增。
- 树无环且所有 relation 引用已知节点。
- 正文解析为空、扫描 PDF 未 OCR、表格表头缺失等情况必须产生结构化 warning。
- 严重错误进入 quarantine，不进入正式索引；轻度 warning 可入库但必须可观测。

### Chunk 门禁

- Chunk 不得只有标题、空白或页码。
- 除明确 fallback 外，不得超过策略 Token 上限。
- 每个 Chunk 必须有非空 `source_node_ids`、`parent_node_id` 和可读 citation。
- 表格行块必须包含表头语义，不得只有单元格值。
- `embedding_text` 不得包含权限密钥、内部调试标记或未授权隐藏文本。
- 硬切、低置信度结构、OCR 低分等情况写入 `quality_flags`。

### 资源限制

Parser Adapter 输入协议支持最大文件大小、PDF 页数、DOM 节点数、嵌套深度、表格行列数和处理超时。应用层不解压未经校验的嵌套压缩包；解析失败必须保留原文、错误码和 Parser 版本，支持后续重试。

## 模块边界

新增模块：

```text
rag_app/document_model.py
  - DocumentTree / DocumentNode / SourceSpan / relation / warning

rag_app/parsing/
  - base.py              ParserAdapter 协议和 ParseLimits
  - markdown.py          Markdown 到 DocumentTree
  - html.py              HTML 到 DocumentTree
  - text.py              纯文本到 DocumentTree
  - pdf.py               PDF page/layout block 到 DocumentTree
  - registry.py          MIME/扩展名路由

rag_app/chunks/
  - models.py            ChunkRecord / ChunkingPolicy
  - tokenizer.py         TokenCounter 接口与默认估算器
  - builder.py           通用树遍历、父子和相邻关系
  - narrative.py         段落/句子切分
  - legal.py             条/款/项切分
  - table.py             整表/行组/单行切分
  - quality.py           Chunk 门禁
```

现有模块职责：

- `rag_app/document_parts.py` 保留为兼容外观，内部由 DocumentTree 投影为旧 `DocumentPart` 列表。
- `rag_app/chunking.py` 保留现有文本 API，作为无结构输入的 fallback 和兼容层。
- `ingest.py` 使用新的 `parse_document -> build_chunks` 主链路，再将 `ChunkRecord` 投影到 Chroma metadata 和现有图谱记录。
- `rag_app/metadata.py` 从 `ChunkRecord` 构建 citation，保留旧函数供兼容测试使用。

## 兼容和迁移

1. 新模型不删除 `DocumentPart`、`chunk_document_part_text` 和 `markdown_chunk_text`。
2. 先为新 Parser/Chunker 建立单元和黄金快照测试，再切换 `ingest.py`。
3. 新 `INDEX_VERSION` 使用 `document-tree-v2`，使现有 manifest 必然触发全量重建。
4. 旧 Chunk ID 不保持不变，因为它只是“路径 + 顺序号”；迁移报告必须明确说明 ID 变更。
5. 检索 API 的上下文字段保持兼容，同时增加 parent/source node、section path、page range 和 quality flags。
6. 不修改用户已有的 Eval 文件；新增针对结构召回的评估集。

## 可观测性

每份文档记录：

- Parser 名称、版本和总耗时。
- 各 node type 数量、最大深度和低置信度节点数。
- 原文字符数、可索引字符数和覆盖率。
- Chunk 数、Token 分布、硬切数和超短 Chunk 数。
- 表格数、行数和表头缺失数。
- PDF 空页、OCR required 页和跨页归并数。
- warning/error 代码、是否 quarantine 及重试次数。

不记录未脱敏的全文到普通日志。

## 测试策略

### 单元测试

- Markdown：标题栈、跳级标题、front matter、列表、表格、代码和图片。
- HTML：h1～h6、导航去噪、嵌套 article、表格、rowspan/colspan、代码和 DOM path。
- PDF：页节点、重复页眉/页脚、跨页法条、空扫描页和缺失 bbox fallback。
- 表格：小表、大表、无表头、超长单元格和行组 Token 上限。
- Chunk：上下文前缀、父子关系、相邻链、稳定 ID、overlap 和质量标记。

### 黄金快照

为每种格式保留小型代表文档，比较标准化后的 DocumentTree JSON，忽略耗时等非确定字段。Parser 版本升级必须显式审核快照变更。

### 端到端测试

- 实际 `ingest.py` 能索引 Markdown、HTML 和多页 PDF。
- 跨页条款查询能命中子块并回溯父节点。
- 表格单行问题能命中包含列名的行块。
- 旧检索 API 和图谱索引不因新 metadata 字段失效。
- 第二次对相同文档建索引时节点和 Chunk ID 保持稳定。

### 不变式和回归门禁

- 树结构、ID、源位置和 Chunk 长度不变式必须全部通过。
- 现有完整测试套件必须通过。
- 新增结构化检索 Eval，至少覆盖标题路径、表格行、PDF 跨页和无答案扫描页。

## 验收标准

1. 相同输入可重现生成相同 DocumentTree 和 Chunk ID。
2. Markdown 和 HTML 中的标题路径会出现在 `embedding_text` 与 Chunk metadata 中。
3. PDF 保留页节点与页码，支持确定性跨页法条归并；无 OCR 的扫描页不被伪装为完整可检索文档。
4. 表格能生成整表/行组/单行证据，行块包含列名。
5. 所有 Chunk 可回溯到父节点、源节点、文档版本和页码/DOM path（原格式能提供时）。
6. 严重 Parse/Chunk 质量问题阻止发布，轻度问题产生可观测 warning。
7. 现有 `DocumentPart`、文本切块函数、检索 API 和图谱写入保持兼容。
8. 全部新旧测试通过，并有明确的索引版本升级和回滚说明。
