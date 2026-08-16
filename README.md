# Minimal RAG

这是一个从零学习 RAG 的最小命令行项目。当前版本使用本地 embedding 模型、Chroma 向量数据库和 DeepSeek 生成答案。

RAG 的核心流程：

1. 读取本地文档。
2. 把文档切成小块。
3. 用本地 embedding 模型把文本变成向量。
4. 用户提问时也生成问题向量，并检索最相似的文本块。
5. 从 Chroma 取回最相关的上下文。
6. 把检索结果和问题一起发给 DeepSeek 回答。

## 1. 创建虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 配置 DeepSeek API Key

```bash
cp .env.example .env
```

然后编辑 `.env`：

```text
DEEPSEEK_API_KEY=你的真实 key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
RAG_EMBEDDING_LOCAL_ONLY=false
RAG_PREWARM_EMBEDDING=true
RAG_ENABLE_QUERY_REWRITE=true
RAG_ENABLE_HYBRID=true
RAG_ENABLE_RERANK=true
RAG_RERANK_MODEL=BAAI/bge-reranker-base
RAG_RETRIEVAL_CANDIDATES=12
RAG_CONTEXT_LIMIT=4
RAG_CONTEXT_MAX_CHARS=4000
RAG_DEDUPE_SIMILARITY=0.92
RAG_MAX_CHUNKS_PER_SOURCE=2
RAG_VISIBILITY=public
RAG_DOC_TYPE=knowledge
RAG_ENABLE_GRAPH=false
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
RAG_GRAPH_MAX_EVIDENCE=8
RAG_AGENT_MAX_STEPS=4
RAG_ENABLE_AGENT_TRACE=true
RAG_ENABLE_IMAGE_DESCRIPTION=false
DEEPSEEK_VISION_BASE_URL=http://127.0.0.1:8000/v1
DEEPSEEK_VISION_API_KEY=your-deepseek-vl-api-key-or-local-token
DEEPSEEK_VISION_MODEL=deepseek-vl2
```

不要把 `.env` 提交到 git。

安全提醒：

- `.env` 已经写入 `.gitignore`，正常 `git add .` 不会上传它。
- `.env.example` 可以上传，因为它只放占位符，不放真实 key。
- 如果你误把真实 key 提交过，立刻去 DeepSeek 控制台撤销这个 key，再生成新的 key。
- 如果 `.env` 已经被 Git 跟踪过，先运行 `git rm --cached .env`，再提交删除跟踪记录。

## 4. 准备知识库文档

把 `.md`、`.txt`、`.html` 或 `.htm` 文件放进 `knowledge/`。图片文件可以配 sidecar 描述一起放入，例如 `diagram.png` + `diagram.png.txt`。项目已经带了 `knowledge/example.md` 和 `knowledge/html-example.html`。

## 5. 建索引

```bash
python ingest.py
```

第一次运行会下载本地 embedding 模型 `BAAI/bge-small-zh-v1.5`，后续会复用缓存。第一次开启 rerank 时还会下载 `BAAI/bge-reranker-base`。模型已经下载成功后，可以把 `.env` 里的 `RAG_EMBEDDING_LOCAL_ONLY` 改成 `true`，让模型加载只使用本地缓存。

如果 RAG 服务作为 HTTP 后端长期运行，建议保留 `RAG_PREWARM_EMBEDDING=true`。这样服务启动时会提前加载 embedding 模型并执行一次轻量 warmup，避免第一个用户检索请求承担模型冷启动耗时。测试或极轻量本地脚本可以把它设为 `false`。

这一步会：

- 读取 `knowledge/`
- 对 Markdown 按标题 section 优先切分，对普通文本、PDF 页和视频字幕按递归策略切分
- 生成本地 embedding 向量
- 为每个 chunk 生成 `source_path`、`title`、`chunk_index`、`citation` 等元数据
- 为每个 chunk 写入 `visibility` 和 `doc_type`，用于检索过滤
- 写入本地 `.chroma/` Chroma 向量数据库
- 写入 `.rag_manifest.json`，记录每个文档的内容哈希和 chunk 数量

## 6. 提问

```bash
python ask.py "RAG 是什么？"
```

如果一切正常，你会看到基于 `knowledge/example.md` 的中文回答和来源。

## 7. 运行检索评估

```bash
python eval_retrieval.py
```

评估集在 `evals/retrieval.jsonl`，每一行是一个问题和它应该命中的来源：

```json
{"question":"RAG 是什么？","expected_sources":["example.md · RAG 入门示例 · chunk 1"]}
```

这个脚本不会调用 DeepSeek，只检查检索是否找到了正确 chunk。当前会输出 `source hit rate`、`Recall@K` 和 `MRR`，用于比较不同 chunk 策略、embedding 模型、rerank 模型和参数。生产 RAG 通常会维护几十到几百条这种真实问题，并跟踪指标趋势。

## 8. 运行工业级 Eval 第一版

```bash
python eval_rag.py
```

`eval_rag.py` 是面向真实项目的评估入口，当前先覆盖 RAG 服务最关键的检索与上下文质量，不调用 DeepSeek，也不接 LLM-as-judge。它会：

- 读取 JSONL 评估集，标准来源字段为 `expected_sources`。
- 对每条 case 调用当前 RAG 检索链路。
- 计算 `passRate`、`Recall@K`、`Precision@K`、`MRR`、`NDCG@K`。
- 统计上下文长度、重复来源率等 context 质量信号。
- 按 `category` 汇总，方便区分基础问题、对比问题、排障问题等不同能力。
- 输出 JSON 和 Markdown 报告到 `evals/reports/`。
- 写入 `logs/rag_traces.jsonl`，保留每条 case 的检索参数和来源。

推荐的新评估集格式：

```json
{"id":"case-1","category":"basic","difficulty":"normal","question":"RAG 是什么？","expected_sources":["example.md · RAG 入门示例 · chunk 1"],"retrieval":{"topK":4}}
```

完整字段模板见 `evals/retrieval_full_example.jsonl`，字段含义见 `docs/eval_dataset_fields.md`。真实项目里建议先复制完整模板，再按当前 case 的评估目标删减可选字段。

新增或修改评估集后，先做本地校验：

```bash
python eval_dataset_check.py evals/retrieval.jsonl
```

也可以一次校验多个文件：

```bash
python eval_dataset_check.py evals/retrieval.jsonl evals/answers.jsonl
```

校验器会检查 JSONL 是否合法、`id` 是否重复、`question` 和 `expected_sources` 是否为空、`category` 和 `difficulty` 是否在允许范围内。

可用参数：

```bash
python eval_rag.py --dataset evals/retrieval.jsonl --k 4 --report-dir evals/reports
```

多个评估集可以合并运行：

```bash
python eval_rag.py \
  --dataset evals/retrieval_basic.jsonl \
  --dataset evals/retrieval_hard.jsonl
```

如果要把它放进 CI，可以加：

```bash
python eval_rag.py --fail-on-regression
```

如果要和上一份报告做回归门禁：

```bash
python eval_rag.py \
  --baseline-report evals/reports/baseline.json \
  --regression-tolerance 0.02 \
  --fail-on-regression
```

这会读取 baseline JSON 的 `summary`，逐项比较当前指标。指标下降超过 `--regression-tolerance` 才算退化，避免小幅浮动误伤 CI。`--fail-on-regression` 在任意 case 未通过或 baseline 指标退化时返回非 0。

## 9. 运行答案评估

```bash
python eval_answers.py
```

答案评估集在 `evals/answers.jsonl`，每一行包含问题、期望来源和答案必须包含的关键事实：

```json
{"question":"RAG 是什么？","expected_sources":["example.md · RAG 入门示例 · chunk 1"],"must_contain":["检索增强生成"]}
```

这个脚本会调用 DeepSeek，检查两件事：

- 答案最终是否带有程序侧验证过的来源。
- 答案是否包含关键事实词。

这不是完整的自动评分系统，但已经是 groundedness eval 的最小雏形。生产系统会继续加入 LLM-as-judge、人工标注集、幻觉分类、引用准确率和回归趋势。

## 10. 查看 trace 日志

`ask.py`、`eval_retrieval.py`、`eval_rag.py` 和 `eval_answers.py` 会把运行记录写到：

```text
logs/rag_traces.jsonl
```

每一行是一个 JSON 事件，包含：

- `kind`：`ask`、`eval_retrieval`、`eval_rag` 或 `eval_answer`
- `question`：用户问题
- `sources`：最终检索来源
- `metadata`：检索参数、filter、耗时、是否命中等

`logs/` 已经写入 `.gitignore`，不会上传到 GitHub。生产系统通常会把这些 trace 写入数据库、OpenTelemetry、Langfuse、Arize Phoenix 或自建日志平台。

## 11. 文档变更检测

`ingest.py` 会维护一个本地 manifest：

```text
.rag_manifest.json
```

里面记录每个文档的：

- `source_path`
- `content_hash`
- `chunk_count`

每次运行 `python ingest.py` 时，会先比较新旧 manifest 并打印变化过的文档。当前版本已经会增量更新 Chroma：

- 只重新 embedding 变化过的文档
- 删除 Chroma 中已不存在文档的 chunk
- 对未变化文档跳过处理

生产系统通常还会继续加入历史版本、更新时间、后台任务队列、失败重试和并发锁，避免多个索引任务同时写同一个 collection。

## 文件说明

- `rag_app/chunking.py`：切分文本。
- `rag_app/documents.py`：读取本地文档。
- `rag_app/document_parts.py`：把文件拆成 text/table/code/image/pdf_page/video_transcript 等 DocumentPart，并渲染成可索引文本。
- `rag_app/multimodal.py`：把图片和 sidecar 描述规范化为可索引文本。
- `rag_app/vision.py`：封装可选 DeepSeek-VL 兼容视觉描述服务。
- `rag_app/parsers.py`：解析 Markdown、纯文本和 HTML。
- `rag_app/embedding.py`：调用本地 embedding 模型。
- `rag_app/metadata.py`：生成来源、标题、chunk 序号和 citation。
- `rag_app/chroma_helpers.py`：把 Chroma 查询结果转成 RAG 上下文。
- `rag_app/query_rewriting.py`：把用户问题扩展成多路检索 query。
- `rag_app/hybrid.py`：关键词检索和 RRF 融合。
- `rag_app/retrieval_config.py`：读取检索参数、filter、rerank 和图谱开关。
- `rag_app/retrievers/`：统一检索器接口和编排器，当前包含 vector、keyword、knowledge_graph 三类检索器。
- `rag_app/context_packing.py`：按预算选择最终上下文。
- `rag_app/redundancy.py`：去掉重复或高度相似的上下文。
- `rag_app/semantic_diversity.py`：在候选池中优先选择信息增量更高的上下文，避免重复文档挤占最终 top-k。
- `rag_app/diversity.py`：限制单个来源占用过多上下文位置。
- `rag_app/reranking.py`：用 cross-encoder reranker 重排序召回结果。
- `rag_app/entity_extraction.py`：用确定性规则从 chunk 中抽取实体和关系。
- `rag_app/graph_store.py`：封装可选 Neo4j 图谱写入；未启用图谱时使用空实现。
- `rag_app/evals.py`：读取评估集并判断检索是否命中预期来源。
- `rag_app/eval/`：工业级 eval 第一版，包含数据集加载、检索指标、上下文指标、报告和回归比较。
- `rag_app/answer_eval.py`：检查答案是否包含预期来源和关键事实。
- `rag_app/generation.py`：调用 DeepSeek 生成答案。
- `rag_app/tracing.py`：写入本地 JSONL trace 日志。
- `rag_app/index_manifest.py`：记录文档哈希和 chunk 数量，用于变更检测。
- `rag_app/vector_index.py`：教学用的纯 Python 向量索引，便于理解余弦相似度。
- `rag_app/prompting.py`：组装 RAG prompt。
- `rag_app/query_understanding/`：查询理解和意图识别模块，当前支持可选 `semantic_filter`。
- `rag_app/rag_service.py`：面向 Agent 的 RAG evidence package 编排层。
- `ingest.py`：建立本地向量索引。
- `ask.py`：检索并调用 DeepSeek 回答。
- `eval_retrieval.py`：运行检索评估，不调用大模型。
- `eval_rag.py`：运行工业级 RAG 检索与上下文评估，输出 JSON/Markdown 报告。
- `eval_dataset_check.py`：本地校验 eval JSONL 数据集。
- `eval_answers.py`：运行答案评估，会调用 DeepSeek。

## 当前检索方式

当前项目已经不是关键词重合检索，而是 embedding + Chroma 向量语义检索：

```text
文本 chunk -> embedding 向量 -> 保存到 Chroma
用户问题 -> embedding 向量 -> Chroma 相似度搜索 -> DeepSeek 回答
```

这比关键词检索更接近生产 RAG。当前项目还支持 hybrid search，把 Chroma 向量召回和关键词召回融合起来。真正生产环境通常还会继续加入权限过滤、更完整的评估集和在线监控。

## 当前检索器架构

检索逻辑已经从单个大函数拆成统一的 retriever 架构：

```text
RagService
  -> RetrieverOrchestrator
      -> VectorRetriever
      -> KeywordRetriever
      -> KnowledgeGraphRetriever
  -> RRF / rerank / semantic diversity / source diversity / context packing
```

- `VectorRetriever`：负责 Chroma 向量召回，适合语义相似问题。
- `KeywordRetriever`：负责精确匹配和词法匹配，适合产品名、错误码、函数名、专有名词。
- `KnowledgeGraphRetriever`：当前只保留检索器接口和 warning，占位未来的图谱检索实现。

这样做的目的不是为了多写几个类，而是让 RAG service 和底层检索方式解耦。以后要把关键词检索换成 BM25、把向量库换成 Milvus，或者把知识图谱服务独立出去，都可以在 retriever 边界内替换。

## 当前语义多样性方式

为了避免多份近似文档挤占最终 `top-k`，检索阶段会先召回较大的候选池，再从候选池里选择最终上下文：

```text
retrievers -> RAG_RETRIEVAL_CANDIDATES 候选
RRF / rerank -> 保留候选排序
semantic diversity -> 优先选择不重复的信息
source diversity -> 限制单个来源占比
context packing -> 返回给 Agent 或模型
```

例如 `RAG_CONTEXT_LIMIT=2` 时，如果前三个候选是：

```text
1. a.md：RAG 会先检索上下文再回答
2. b.md：RAG 会先检索上下文再回答
3. c.md：rerank 会给候选段落打分
```

最终会优先返回 `a.md` 和 `c.md`，而不是让 `a.md`、`b.md` 两条重复内容占满窗口。当前实现属于检索阶段优化，不会删除索引里的原始文档。

## 当前 RAG 微服务方式

项目新增了一组面向 Agent 的轻量微服务接口。这个接口只返回证据包，不直接调用 DeepSeek 生成最终答案：

```text
GET  /api/rag/health
POST /api/intent/understand
POST /api/rag/retrieve
```

最小检索请求：

```json
{
  "query": "生产级 RAG 中 rerank 有什么缺点？"
}
```

Agent 也可以显式传入 retrieval policy。RAG service 不负责自动猜测动态 `topK`，只负责执行和保护参数：

```json
{
  "query": "生产级 RAG 中 rerank 有什么缺点？",
  "retrieval": {
    "topK": 8,
    "contextLimit": 4,
    "maxContextChars": 4000,
    "hybrid": true,
    "rerank": true,
    "queryRewrite": true,
    "graphRag": false
  }
}
```

也可以传 `retrievalPreset`，由服务展开成一组默认检索参数；如果同时传 `retrieval` 字段，显式字段会覆盖 preset：

```json
{
  "query": "对比 rerank 和 query rewrite",
  "retrievalPreset": "compare",
  "retrieval": {
    "topK": 18
  }
}
```

当前 preset 包括：`simple`、`normal`、`deep`、`compare`、`summary`、`troubleshooting`。

当前网关层会校验：

```text
1 <= topK <= 50
1 <= contextLimit <= 20
500 <= maxContextChars <= 20000
contextLimit <= topK
```

这样 Agent 可以按任务复杂度动态调整参数，但 RAG service 会防止过大的候选数量、上下文数量或不一致配置进入检索层。

返回结构会包含：

```text
query              原始 query、standalone query、rewrite 后 query
queryUnderstanding 查询理解过程
contexts           可用于 Agent 组 prompt 的证据 chunk
graphEvidence      图谱证据预留字段
sources            可引用来源
metadata           检索策略、耗时、数量
warnings           降级或未实现能力说明
```

如果 `responseMode.includeDebug=true`，`metadata.retrieval.debug` 会返回检索链路摘要，包括 retriever 候选、RRF、rerank、dedupe、semantic diversity 和 context packing 后的来源列表。默认不返回 debug，避免正常响应变大。

第一版默认让 Agent 传入已经处理好的 clean query。如果调用方显式开启：

```json
{
  "queryUnderstanding": {
    "strategy": "semantic_filter"
  }
}
```

RAG 服务会先对 conversation messages 做保守的噪声过滤和指代补全，再用生成的 standalone query 检索。

注意：knowledge graph 本轮还没有在 `/api/rag/retrieve` 中实现具体检索，只作为未来检索类型预留。即使请求里传 `graphRag=true`，服务也只会返回空 `graphEvidence` 和 `graph_retrieval_not_implemented` warning。后续会把图谱作为独立检索类型抽象出去。

## 当前 chunking 方式

Markdown 文件会优先按标题结构切分：

```text
# 一级标题
内容...

## 二级标题
内容...
```

每个标题 section 会尽量作为一个 chunk；如果 section 太长，会继续按段落、句子递归切分，最后才使用字符长度兜底。普通 `.txt`、PDF 页文本、视频字幕文本也走递归切分：

```text
标题结构 -> 段落 -> 句子 -> 字符长度兜底
```

相邻 chunk 默认会保留约 15% 的 overlap，减少边界语义丢失。表格和代码会变成独立 `table` / `code` part，当前保持完整块，不走普通纯文本切分；后续可以接入 Unstructured、Tree-sitter 或专用表格解析器做更细粒度结构化。

## 当前文档解析方式

当前支持：

- `.md`
- `.txt`
- `.html`
- `.htm`
- `.pdf`
- `.mp4`
- `.mov`
- `.m4v`
- `.webm`

Markdown 解析会识别 fenced code block 和 pipe table，并把它们拆成独立 `code` / `table` part；主 `text` part 会移除这些结构块，避免重复索引。HTML 解析会移除 `<script>` 和 `<style>` 内容，识别 `<table>`、`<pre>`、`<code>`，并将正文、表格、代码拆成不同 part。

PDF 当前先支持文本型 PDF：系统会按页抽取文字，每一页生成一个 `pdf_page` part，并在可索引文本中保留文件名和页码，例如：

```text
PDF file: knowledge/manual.pdf
Page: 3

第三页正文...
```

如果 PDF 抽取出的文本里已经包含明确的 Markdown 风格表格或 fenced code 标记，系统会保守拆成 `table` / `code` part 并保留 `page_number`。扫描型 PDF、PDF 页面图片、复杂表格版面和 OCR 暂时还没有实现。生产 RAG 里文档解析通常是很大一块工程：PDF、DOCX、网页正文抽取、表格、图片 OCR、页码、章节层级和版本信息都会影响最终检索质量。

视频当前只支持 sidecar 字幕或转写文本，不直接理解视频画面，也不自动做语音转文字。支持的 sidecar 命名方式包括：

```text
demo.mp4.txt
demo.mp4.vtt
demo.mp4.srt
demo.transcript.txt
demo.vtt
demo.srt
```

最简单的文本格式：

```text
00:00 介绍 RAG 架构
01:23 讲解 rerank
普通补充说明
```

系统会把每一行拆成 `video_transcript` part，并保留时间戳：

```text
Video file: knowledge/demo.mp4
Time: 01:23
Transcript: knowledge/demo.mp4.txt

讲解 rerank
```

## 当前 hybrid search 方式

开启 `RAG_ENABLE_HYBRID=true` 后，检索会变成：

```text
问题 -> embedding -> Chroma 向量召回
问题 -> BM25 -> 关键词召回
向量结果 + 关键词结果 -> Reciprocal Rank Fusion
融合候选 -> rerank -> semantic diversity -> context packing -> DeepSeek
```

向量检索擅长语义相近问题，关键词检索擅长产品名、编号、函数名、错误码、专有名词。当前 keyword retriever 使用轻量 BM25，本地运行且可替换；后续可以迁移到 SQLite FTS5、OpenSearch 或 Elasticsearch。

## 当前 query rewriting 方式

开启 `RAG_ENABLE_QUERY_REWRITE=true` 后，会先把用户问题改写成多路查询。例如：

```text
RAG 是什么？
Retrieval-Augmented Generation 是什么？
检索增强生成 是什么？
```

每个 query 都会走 Chroma 向量召回，然后用 RRF 融合结果。当前版本使用确定性规则，不额外调用 LLM；生产系统常会用 LLM 做 query rewrite、HyDE、multi-query expansion 或按业务词典扩展同义词。

## 当前 rerank 方式

当前项目支持 rerank：

```text
Chroma 先召回 RAG_RETRIEVAL_CANDIDATES 个候选
BAAI/bge-reranker-base 对“问题 + 候选 chunk”逐条打分
选出 RAG_CONTEXT_LIMIT 个最相关 chunk
再交给 DeepSeek 回答
```

向量检索擅长“语义召回”，rerank 擅长“精排判断”。生产 RAG 通常会用这个两阶段流程提升准确率。

## 当前 context packing 方式

最终交给 DeepSeek 的上下文会受两个参数控制：

```text
RAG_CONTEXT_LIMIT=4
RAG_CONTEXT_MAX_CHARS=4000
```

`RAG_CONTEXT_LIMIT` 控制最多使用多少个 chunk，`RAG_CONTEXT_MAX_CHARS` 控制上下文总字符预算。系统会按检索/rerank 后的顺序尽量装入预算，并至少保留第一条上下文。生产系统通常会用 token 预算、来源多样性、去重和摘要压缩来做更精细的 context packing。

## 当前去重方式

最终 context packing 前会先去重：

```text
RAG_DEDUPE_SIMILARITY=0.92
```

系统会先按 `source` 精确去重，再按文本 token 余弦相似度去掉高度相似 chunk。阈值越低，去重越激进；如果想临时关闭相似文本去重，可以设置成大于 `1.0`，例如 `1.1`。

## 当前来源多样性方式

去重后、context packing 前，会限制每个来源最多进入多少个 chunk：

```text
RAG_MAX_CHUNKS_PER_SOURCE=2
```

这样可以避免一个长文档占满全部上下文，让回答有机会综合多个来源。值越小，来源越分散；值越大，越偏向保留相关性排序。设置为 `0` 或负数可以临时关闭这个限制。

## 当前知识图谱方式

项目可以选择性把文档、chunk、实体和关系写入 Neo4j：

```text
RAG_ENABLE_GRAPH=false
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-neo4j-password
NEO4J_DATABASE=neo4j
RAG_GRAPH_MAX_EVIDENCE=8
RAG_AGENT_MAX_STEPS=4
RAG_ENABLE_AGENT_TRACE=true
```

默认关闭图谱索引，所以没有安装 Neo4j 时，`python ingest.py` 仍然只写 Chroma。打开 `RAG_ENABLE_GRAPH=true` 并配置 Neo4j 后，ingest 会额外写入：

- `Document`
- `Chunk`
- `Entity`
- `HAS_CHUNK`
- `MENTIONS`
- `MENTIONED_IN`
- `RELATED_TO`

如果 Chroma 已经是最新的，但之后才开启并配置图谱，`python ingest.py` 也可以把现有文档回填到 Neo4j，而不需要重写 Chroma。

提问时，`ask.py` 会先做普通向量检索，再尝试从 Neo4j 取图谱证据。`RAG_GRAPH_MAX_EVIDENCE` 用来限制发送给模型的图谱证据条数。只有实际取到图谱证据时才会使用 GraphRAG prompt；没有配置 Neo4j、图谱关闭或没有取到证据时，会回退到普通 RAG prompt。

第一版实体关系抽取是确定性规则：标题、英文缩写、中文技术术语会被识别为实体，同一个 chunk 里共同出现的实体会建立 `RELATED_TO`。这比 LLM 抽取更保守，但更适合学习和测试。后续可以把抽取器替换成 DeepSeek JSON 抽取。

## 当前 Agent/ReAct 方式

`agent_ask.py` 提供一个轻量 ReAct 风格入口：

```bash
python agent_ask.py "RAG 是什么？"
```

当前 Agent 使用确定性工具顺序，方便学习和调试：

1. `retrieve_vector_context`
2. `retrieve_graph_context`
3. `inspect_sources`
4. `answer_with_evidence`

每一步都会生成 trace，包括 thought、action、action input 和 observation。`RAG_AGENT_MAX_STEPS` 控制最多执行多少步，`RAG_ENABLE_AGENT_TRACE` 控制是否保留 trace 配置。第一版不让 LLM 自己选择工具，目的是先把工具边界和可观测性做清楚；后续可以升级成 DeepSeek JSON tool plan 或 LangGraph。

## 当前多模态方式

当前项目支持把图片作为“带描述的媒体资产”进入 RAG 流程。支持的图片后缀：

```text
.png
.jpg
.jpeg
.webp
```

默认情况下，图片本身不会被 DeepSeek 文本模型直接理解；系统只会索引 sidecar 描述文本。支持的 sidecar 命名方式包括：

```text
diagram.png.txt
diagram.png.md
diagram.txt
diagram.md
```

例如放入：

```text
knowledge/architecture.png
knowledge/architecture.png.md
```

`python ingest.py` 会把 `architecture.png.md` 中的描述渲染成一段明确标记的文本，并以 `architecture.png` 作为来源写入 Chroma 和可选 Neo4j。这样做的好处是边界诚实：当前阶段索引的是人或工具提供的图片描述，不是假装模型已经理解像素。

Markdown 和 HTML 文档中引用的图片也会被拆成独立的 `image` part：

```markdown
![RAG 架构图](architecture.png)
```

这类图片会索引：

```text
图片 alt 文本
图片前后文
同名 sidecar 描述或可选视觉模型描述
```

如果一张图片已经被 Markdown/HTML 引用，系统不会再把它作为裸图片重复索引。这样可以保留“图片属于哪个文档”的关系，也能让后续 PDF 页面图片、视频关键帧等媒体资产继续复用同一套 DocumentPart 模型。

如果你想使用 DeepSeek 系列的多模态能力，当前项目走的是 DeepSeek-VL / DeepSeek-VL2 兼容接口，而不是默认的 DeepSeek 文本 chat 接口。开启方式：

```text
RAG_ENABLE_IMAGE_DESCRIPTION=true
DEEPSEEK_VISION_BASE_URL=http://127.0.0.1:8000/v1
DEEPSEEK_VISION_API_KEY=你的本地服务 token 或兼容服务 key
DEEPSEEK_VISION_MODEL=deepseek-vl2
```

这个地址应该指向你自己部署的 DeepSeek-VL2 或其他 OpenAI-compatible 视觉服务。官方托管 DeepSeek 文本 API 目前适合 `ask.py` 的文本问答；图片描述入口默认关闭，避免 ingest 时意外把本地图片发到外部服务。sidecar 仍然优先于模型生成描述，因为人工或业务系统生成的图片说明通常更稳定、更容易审计。

## 当前引用方式

每个 chunk 写入 Chroma 时会保存一组元数据：

```text
source_path: knowledge/example.md
source_name: example.md
title: RAG 入门示例
chunk_index: 1
citation: example.md · RAG 入门示例 · chunk 1
part_type: text | table | code | image | pdf_page | video_transcript
```

复合文档还会保留更细的定位字段：

```text
PDF: page_number
Table: table_index, page_number
Code: code_index, language, page_number
Video: start_time, segment_index, transcript_path
Image: media_type, embedded_in, alt_text
```

因此 PDF 和视频的 citation 会尽量带上可定位信息：

```text
manual.pdf · page 3 · chunk 2
demo.mp4 · 01:23 · chunk 1
```

回答时 prompt 会要求模型显示来源，同时 `ask.py` 会在模型答案后确定性打印 `Verified retrieved sources`。生产系统通常不会完全依赖模型自己复述引用，而是由程序侧把真实检索来源附在答案后面。

## 当前权限过滤方式

每个 chunk 默认会写入：

```text
visibility: public
doc_type: knowledge
```

查询时 `RAG_VISIBILITY` 和 `RAG_DOC_TYPE` 会转成 Chroma metadata filter。比如默认配置只会检索：

```text
visibility = public
doc_type = knowledge
```

RAG 微服务接口还支持更多可选 filter：

```json
{
  "filters": {
    "visibility": "public",
    "docType": "knowledge",
    "partType": "table",
    "sourceType": "pdf",
    "authorityLevel": "official",
    "expired": false,
    "effectiveDateFrom": "2026-01-01",
    "effectiveDateTo": "2026-12-31"
  }
}
```

这只是生产权限系统的最小雏形。真实公司知识库通常会把 metadata 扩展成 `tenant_id`、`department`、`allowed_user_ids`、`allowed_group_ids`、`document_version` 等，并且必须在检索前过滤，不能先把无权限内容交给模型再要求模型不要说。
