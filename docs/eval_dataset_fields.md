# Eval 数据集字段说明

Eval 数据集使用 JSONL：一行一个 JSON 对象。来源字段统一使用 `expected_sources`。

## 推荐完整格式

```json
{
  "id": "retrieval-basic-001",
  "category": "basic",
  "difficulty": "easy",
  "question": "RAG 是什么？",
  "expected_sources": ["example.md · RAG 入门示例 · chunk 1"],
  "expected_answer": "RAG 是检索增强生成，会先检索知识库，再把相关上下文交给大模型生成回答。",
  "must_contain": ["检索增强生成", "知识库"],
  "must_not_contain": ["不需要检索"],
  "filters": {
    "visibility": "public",
    "docType": "knowledge",
    "partType": "text",
    "sourceType": "markdown",
    "authorityLevel": "official",
    "expired": false
  },
  "retrieval": {
    "preset": "normal",
    "topK": 4,
    "candidates": 12,
    "maxContextChars": 4000
  },
  "metadata": {
    "owner": "rag-team",
    "tags": ["retrieval", "basic"],
    "note": "字段说明示例"
  }
}
```

## 字段含义

| 字段 | 必填 | 类型 | 作用 |
| --- | --- | --- | --- |
| `id` | 建议必填 | string | Case 的稳定编号。报告、baseline 对比、失败排查都靠它定位。 |
| `category` | 可选 | string | 用来分组统计，例如 `basic`、`hard`、`filter`、`context_quality`。 |
| `difficulty` | 可选 | string | 难度标签：`easy`、`normal`、`hard`。用于观察模型在困难问题上的退化。 |
| `question` | 必填 | string | 用户问题，也是检索 query 的输入。 |
| `expected_sources` | 必填 | string array | 期望命中的来源。用数组是因为一个问题可能有多个正确证据来源。 |
| `expected_answer` | 可选 | string | 参考答案。当前检索 eval 不直接使用，后续 answer eval / LLM judge 会用。 |
| `must_contain` | 可选 | string array | 答案必须包含的关键事实词。用于简单 groundedness / correctness 检查。 |
| `must_not_contain` | 可选 | string array | 答案不应该出现的错误说法。后续答案评估会用。 |
| `filters` | 可选 | object | 期望检索时使用的业务过滤条件，例如权限、文档类型、是否过期。 |
| `retrieval` | 可选 | object | 本 case 单独覆盖的检索参数，例如 `topK`、`candidates`、`maxContextChars`。 |
| `metadata` | 可选 | object | 标注信息，不参与检索评分。可放 owner、tags、备注、来源等。 |

## category 建议

| 值 | 使用场景 |
| --- | --- |
| `basic` | 基础知识问答，验证最基本的召回能力。 |
| `hard` | 难例，例如相似文档、重复文档、边界表达、同义改写。 |
| `filter` | 权限、文档类型、时间、可见性等过滤能力。 |
| `context_quality` | 观察上下文长度、重复来源率、信息覆盖。 |
| `answer_groundedness` | 答案是否忠于检索来源。 |
| `routing` | 查询理解、意图识别、是否选对检索策略。 |
| `compare` | 对比类问题，需要多个来源共同回答。 |
| `summary` | 总结类问题，通常需要更大的上下文窗口。 |
| `troubleshooting` | 排障类问题，常包含错误码、日志、现象描述。 |

## retrieval 字段

| 字段 | 类型 | 作用 |
| --- | --- | --- |
| `preset` | string | 检索预设，例如 `simple`、`normal`、`deep`、`compare`、`summary`、`troubleshooting`。 |
| `topK` | int | 最终进入评估的上下文数量。过小可能漏证据，过大可能引入噪声。 |
| `candidates` | int | 初始召回候选数量。通常大于 `topK`，给 rerank / 去重留下空间。 |
| `maxContextChars` | int | 最终上下文字符预算。用于控制 prompt 成本和噪声。 |

## filters 字段

| 字段 | 类型 | 作用 |
| --- | --- | --- |
| `visibility` | string | 可见性，例如 `public`、`private`。 |
| `docType` | string | 文档类型，例如 `knowledge`、`policy`、`faq`。 |
| `partType` | string | 文档部件类型，例如 `text`、`table`、`code`、`image`、`pdf_page`。 |
| `sourceType` | string | 来源文件类型，例如 `markdown`、`html`、`pdf`。 |
| `authorityLevel` | string | 权威等级，例如 `official`、`internal`、`draft`。 |
| `expired` | boolean | 是否过期。 |

## 最小可用格式

```json
{"id":"retrieval-basic-001","category":"basic","difficulty":"easy","question":"RAG 是什么？","expected_sources":["example.md · RAG 入门示例 · chunk 1"]}
```

最小格式能跑，但建议真实项目尽量补全 `id`、`category`、`difficulty`、`expected_sources`、`metadata.owner` 和 `metadata.tags`，这样失败排查会轻松很多。
