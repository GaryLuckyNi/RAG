# RAG Eval 与自动发布设计

日期：2026-08-16

## 目标

将当前分散的 RAG Eval 脚本收敛为一套平台无关的评估与发布门禁系统。GitHub Actions 负责触发，Python 核心负责执行数据治理、检索、答案和性能评估，生成 `SUCCESS`、`FAILED` 或 `INCONCLUSIVE` 门禁结论，并编排候选版本的灰度、晋级、暂停和回滚。

第一版允许生产平台适配器尚未接入，但未实现能力必须返回结构化 `NOT_IMPLEMENTED`，不得返回虚假成功。任何 required 能力缺失都必须暂停发布。

## 范围

包含：

- 统一 Eval CLI、数据模型、Suite、策略、报告和进程退出码。
- `ci-fast`、`index-release` 和 `nightly` 三套评估。
- 数据治理报告契约与门禁。
- 本地或 HTTP 候选检索目标的检索评估。
- 确定性答案、引用、禁止内容和 groundedness 基础检查。
- 候选与生产基线比较。
- 发布状态机、本地状态存储和生产平台协议。
- GitHub Actions CI、索引发布和定期回归工作流。
- 删除重复的顶层 Eval 脚本和 legacy Eval 模块。
- 完整的单元、集成、CLI 和状态机测试。

不包含：

- 选定或强制使用 Kubernetes、Docker Compose 或 systemd。
- 在第一版接入具体的流量管理、向量库 alias、Prometheus、Slack 或远程状态库。
- 保留旧 Eval CLI 的兼容层。
- 修改另一个 session 正在实现的数据治理内部代码。

## 设计原则

1. **Fail closed**：required 检查缺失、报错或样本不足时不得自动晋级。
2. **触发与判定分离**：GitHub Actions 只触发和上传 artifact，评估逻辑全部在可测试的 Python 代码中。
3. **平台无关**：发布、切流、晋级、回滚、指标查询和告警都通过协议边界实现。
4. **证据可追溯**：每个检查保存输入版本、指标、门槛、状态和原因。
5. **不用总分掩盖严重问题**：权限泄漏、敏感信息、关键 case 失败采用零容忍硬门禁。
6. **可逆发布**：自动晋级前必须知道当前稳定版本并具备可用的回滚能力。

## 总体架构

```text
GitHub Actions
    |
    |-- pull_request/push ------> ci-fast
    |-- repository_dispatch ----> index-release
    |-- workflow_dispatch ------> selected suite
    `-- schedule ---------------> nightly
                                      |
                                      v
                              Eval Orchestrator
                                      |
                   +------------------+------------------+
                   |                  |                  |
             Governance Eval    Retrieval Eval      Answer Eval
                   |                  |                  |
                   +------------------+------------------+
                                      |
                                Performance Eval
                                      |
                                      v
                                  Gate Engine
                          SUCCESS / FAILED / INCONCLUSIVE
                                      |
                                      v
                            Release Coordinator
                    candidate -> smoke -> canary -> promote
                              |                  |
                              `-> pause/rollback-'
```

## 代码组织

```text
rag_app/eval/
  __init__.py
  __main__.py            统一 `python -m rag_app.eval` 入口
  cli.py                 参数解析与退出码
  models.py              状态、评估结果和运行上下文
  datasets.py            JSONL 数据加载与校验
  suites.py              Suite 定义与 required/optional 检查
  policies.py            阈值、分类底线和基线对比
  orchestrator.py        执行 Suite 并收集所有结果
  gate.py                聚合最终门禁结论
  governance.py          治理报告适配和质量检查
  retrieval.py           检索执行与指标
  answer.py              答案生成适配和确定性检查
  performance.py         延迟、错误率、空召回率和成本
  regression.py          候选与基线比较
  report.py              JSON/Markdown 报告
  targets.py             本地和 HTTP 检索目标
  release/
    __init__.py
    models.py            发布状态与转换记录
    protocols.py         候选、切流、晋级、回滚、监控协议
    adapters.py          本地实现与显式占位适配器
    state_store.py       本地 JSON 发布状态库
    coordinator.py       幂等发布编排
```

## 统一 CLI

```bash
python -m rag_app.eval validate-dataset evals/retrieval.jsonl
python -m rag_app.eval run --suite ci-fast
python -m rag_app.eval run --suite index-release --candidate candidate-v42
python -m rag_app.eval run --suite nightly --target production
```

退出码：

| 退出码 | 含义 |
| ---: | --- |
| `0` | `SUCCESS` |
| `1` | `FAILED` |
| `2` | `INCONCLUSIVE` |
| `3` | CLI 或 Eval 基础设施无法启动 |

## 状态模型

单项检查状态：

- `PASSED`：检查已执行并达到门槛。
- `FAILED`：检查已执行但违反门槛。
- `ERROR`：检查执行失败，质量未知。
- `NOT_IMPLEMENTED`：所需能力尚未接入。
- `SKIPPED`：Suite 明确不要求该项检查。

整体门禁状态：

- `SUCCESS`：所有 required 检查均为 `PASSED`。
- `FAILED`：至少一个 required 检查真实违反质量门槛。
- `INCONCLUSIVE`：required 检查中存在 `ERROR`、`NOT_IMPLEMENTED` 或证据不足。

`SKIPPED` 只能用于 Suite 中声明为 optional 的检查。required 检查不得通过 `SKIPPED` 绕过门禁。

## 占位能力契约

占位方法不使用空 `pass`，而是返回显式结果：

```python
def promote_candidate(request: PromotionRequest) -> OperationResult:
    """Promote a validated candidate to production.

    Implementation status: NOT_IMPLEMENTED.
    Expected integration: deployment platform or index alias provider.
    """
    return OperationResult.not_implemented(
        capability="candidate_promotion",
        message="Production promotion adapter has not been configured.",
    )
```

每个占位适配器必须：

- 声明 `implementation_status = NOT_IMPLEMENTED`。
- 在类和方法文档中说明职责、输入、输出和推荐接入方式。
- 返回结构化 `OperationResult`。
- 被 required 流程调用时将发布转为 `PAUSED` 且门禁为 `INCONCLUSIVE`。
- 具有测试，防止后续实现仍返回虚假状态。

## 数据治理边界

Eval 不导入数据治理的内部类，只消费版本化 JSON 报告：

```json
{
  "schemaVersion": "1",
  "runId": "governance-20260816-001",
  "candidateIndex": "rag-index-v42",
  "status": "PASSED",
  "metrics": {
    "documentsProcessed": 100,
    "parseFailureRate": 0.0,
    "emptyChunkRate": 0.0,
    "metadataCompleteness": 1.0,
    "permissionMetadataCompleteness": 1.0,
    "criticalViolations": 0
  },
  "artifacts": []
}
```

报告缺失、`schemaVersion` 不受支持、字段缺失或指标无法解析时，治理检查返回 `ERROR`，整体门禁为 `INCONCLUSIVE`。当另一个 session 的治理模块完成后，只需增加该报告输出或薄适配层。

## Eval Suites

### `ci-fast`

触发：Pull Request 和主分支 push。

用途：快速发现代码回退，不修改生产。

required 检查：

- Eval 数据集校验。
- 小样本治理报告与质量门禁。
- 临时候选索引的小型检索黄金集。
- 权限过滤关键 case。
- Eval 框架和发布状态机测试。

optional 检查：

- 少量确定性答案 case。
- 性能冒烟。

### `index-release`

触发：治理流水线的 `repository_dispatch`、主分支发布事件或手动 `workflow_dispatch`。

用途：评估候选索引或候选服务并决定是否自动上线。

required 检查：

- 治理报告完整且无 critical violation。
- 完整检索黄金集。
- 候选与生产基线比较。
- 每个 required category 的最低门槛。
- 确定性答案、引用和权限检查。
- 延迟、错误率、空召回率和成本。
- 候选部署、切流、晋级和回滚能力可用。

任何 required 发布适配器为 `NOT_IMPLEMENTED` 时，流程保持 `PAUSED/INCONCLUSIVE`。

### `nightly`

触发：GitHub Actions `schedule` 或手动运行。

用途：对当前生产版本执行完整定期回归。

检查：

- 最新治理报告。
- 完整检索黄金集。
- 完整或配置化抽样答案 Eval。
- 生产 API 可用性、延迟、错误率和空召回率。
- 与最近成功基线的趋势比较。

`nightly` 默认不修改生产。`FAILED` 或 `INCONCLUSIVE` 产生报告和告警事件，不因外部模型抖动或 Eval 基础设施故障直接回滚一个已稳定运行的版本。

## GitHub Actions

```text
.github/workflows/
  eval-ci.yml
  eval-index-release.yml
  eval-nightly.yml
```

- `eval-ci.yml` 对所有 PR 启动，由 Python 影响分析器决定执行的检查，不仅依赖 YAML path filter。
- `eval-index-release.yml` 支持 `repository_dispatch`、`workflow_dispatch` 和主分支发布事件。
- `eval-nightly.yml` 在 `Asia/Shanghai` 非整点时间运行。
- 生产密钥存放在 GitHub Environment secrets。
- 发布工作流使用 `concurrency: production-rag-release`，保证同一时刻只有一个生产晋级。
- JSON 和 Markdown 报告作为 artifact 上传。
- 工作流不在 YAML 中重复实现质量判定逻辑。

## 发布状态机

```text
CREATED
  -> CANDIDATE_READY
  -> OFFLINE_EVAL_PASSED
  -> SMOKE_PASSED
  -> CANARY_1_PERCENT
  -> CANARY_10_PERCENT
  -> CANARY_50_PERCENT
  -> PROMOTED
```

旁路状态：

- 质量门槛真实失败：`ROLLING_BACK -> ROLLED_BACK`。
- 能力缺失、样本不足或结果不确定：`PAUSED`。
- 执行异常：`PAUSED`。

每次转换持久化：

- release ID、commit SHA、candidate ID 和 current stable ID。
- Eval report ID。
- 触发人或触发事件。
- 起止时间、转换原因和操作结果。
- 回滚目标和 idempotency key。

转换执行顺序为：持久化操作意图，执行外部操作，再持久化结果。不知道当前稳定版本时禁止自动晋级和回滚。

## 默认质量门槛

门槛存储在 Suite 配置中，不硬编码到 evaluator。

### 数据治理

- `criticalViolations == 0`。
- `metadataCompleteness == 1.0`。
- `permissionMetadataCompleteness == 1.0`。
- `parseFailureRate <= 0.01`。
- `emptyChunkRate <= 0.005`。
- candidate 文档数大于零。
- CI 小样本的解析和元数据完整率为 100%。

### 检索

- critical case 通过率为 100%。
- overall pass rate 不低于 95%。
- `Recall@5` 不低于 90%。
- 每个 required category 通过率不低于 85%。
- MRR 和 `NDCG@5` 相对生产基线下降不超过 0.02。
- 权限泄漏 case 为零。

### 答案

- critical case 通过率为 100%。
- 引用只能来自实际检索结果。
- `must_contain` 全部满足。
- `must_not_contain` 全部不出现。
- 权限或敏感内容违规为零。

LLM-as-judge 在选定并用人工标注样本校准前保持 `NOT_IMPLEMENTED`。Suite 可明确将其配置为 optional，但不得默认忽略。

### 性能

- HTTP error rate 不高于 1%。
- P95 延迟相对基线增长不超过 10%。
- 单次请求成本相对基线增长不超过 15%。
- 空召回率不得超过 Suite 指定的基线容差。

样本数低于 Suite 的最小要求时，性能结论为 `INCONCLUSIVE`。

## 错误处理

- 质量不达标是 `FAILED`；网络故障、报告缺失、格式未知或样本不足是 `INCONCLUSIVE`。
- 一个 evaluator 异常不得丢失其他检查结果；orchestrator 继续执行并在报告中记录该异常。
- 只对幂等读操作自动重试。
- 晋级、切流和回滚必须使用 idempotency key。
- 仅当候选版本已部署且稳定目标已知时才可执行自动回滚。
- 报告不得包含 token、API key、密码或完整文档原文。

## 旧代码清理

不保留兼容入口。能力迁移后删除：

- `eval_retrieval.py`：与完整 retrieval evaluator 重复。
- `eval_rag.py`：编排、报告和基线比较迁入统一核心。
- `eval_answers.py`：生成和评分迁入 `rag_app/eval/answer.py`。
- `eval_dataset_check.py`：改为 `validate-dataset` 子命令。
- `rag_app/evals.py`：其简化检索指标与完整实现重复。
- `rag_app/answer_eval.py`：评分模型迁入新 answer evaluator。

迁移后删除对应 legacy 测试，并将覆盖合并到 `tests/eval/`。README 中的旧命令全部替换。

Eval 数据仍可按目标分开，脚本不再分散：

```text
evals/
  retrieval.jsonl
  answers.jsonl
  suites/
    ci-fast.json
    index-release.json
    nightly.json
```

## 第一版实现边界

真实实现：

- 统一 CLI、三个 Suite、状态模型、策略和门禁。
- 数据集校验和治理 JSON 报告契约。
- 本地和 HTTP 检索目标。
- 检索、context、确定性答案和性能指标。
- 基线比较、JSON/Markdown 报告和进程退出码。
- 本地 JSON release state store 和完整状态机。
- GitHub Actions 三个工作流。
- 旧 Eval 入口和重复模块清理。
- README、Suite 示例和运行说明。

显式占位：

| 能力 | 未接入原因 |
| --- | --- |
| 候选索引构建 | 等待并行数据治理 session 接入 |
| 生产索引 alias 切换 | 尚未指定向量库生产部署方式 |
| Canary 流量控制 | 尚未指定生产发布平台 |
| 服务自动回滚 | 尚未指定生产发布平台 |
| 在线指标查询 | 尚未指定监控平台 |
| LLM-as-judge | 尚未选择和校准评判模型 |
| Slack/邮件告警 | 尚未指定告警渠道 |
| 远程状态与基线存储 | 第一版使用本地 JSON |

## 测试策略

```text
tests/eval/
  test_datasets.py
  test_governance.py
  test_retrieval.py
  test_answer.py
  test_performance.py
  test_policies.py
  test_gate.py
  test_orchestrator.py
  test_release.py
  test_cli.py
  test_workflows.py
```

测试必须覆盖：

- 每个 evaluator 的通过、质量失败、执行错误和样本不足。
- 治理契约的版本、缺少字段和阈值边界。
- 统一门禁的 `SUCCESS`、`FAILED` 和 `INCONCLUSIVE`。
- 非法状态转换拒绝。
- 假适配器驱动的完整成功、失败、暂停和回滚流程。
- 占位适配器始终阻止 required 晋级。
- CLI 命令和四类退出码。
- GitHub Actions YAML 包含预期触发、artifact 和 concurrency 配置。
- 旧模块和旧命令不再出现在源码、测试和 README。
- 完整现有测试集，确认清理不影响问答和检索服务。

## 并行开发边界

Eval 改造在独立 worktree 和分支中进行。实现期间不修改 `rag_app/governance/`和另一个 session 正在迁移的治理测试。集成只通过版本化治理 JSON 报告进行。

如果并行治理分支修改 `ingest.py`、`requirements.txt` 或 README，Eval 分支在合并时保留治理分支的实现，只手工整合 Eval 所需的命令和文档章节。

## 验收标准

1. 所有 Eval 能力只通过 `python -m rag_app.eval` 访问。
2. 六个 legacy Eval 脚本/模块被删除，且有效能力已迁移。
3. 三个 Suite 可生成统一 JSON/Markdown 报告和可预测退出码。
4. required 检查的质量失败产生 `FAILED`，能力缺失或证据不足产生 `INCONCLUSIVE`。
5. 任何占位发布适配器都无法使候选版本到达 `PROMOTED`。
6. 假适配器可验证完整 Canary、自动晋级和自动回滚路径。
7. GitHub Actions 完成 PR CI、索引发布和 nightly 三类触发。
8. 全量测试通过，且实现不修改并行数据治理模块的内部代码。
