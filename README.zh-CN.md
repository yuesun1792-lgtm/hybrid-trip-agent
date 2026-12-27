[English](README.md) | [简体中文](README.zh-CN.md)

# EuroTrip Agent

一个旅行规划原型，结合多轮对话、有证据支撑的目的地比较、结构化行程和基于当前状态的局部修改。受控工作流连接模型供应商、本地检索和有明确边界的 MCP 地点解析节点，在提交行程版本前执行校验。

技术栈为 **FastAPI、Pydantic、NumPy、OpenAI / Anthropic、MCP 和 Streamlit**。本文描述 `f82408d` 中的实现，以及文档和仓库卫生方面的更新。

## 核心工程能力

| 能力 | 实现与证据 |
| --- | --- |
| 多轮规划 | 创建与修改共用工作流；先分析候选目的地概要，再对选中目的地进行详细研究。[调度器](backend/app/planning/unified_planner.py) · [测试](tests/test_unified_planning.py) |
| 模型集成 | 适配 OpenAI Responses 与 Anthropic Messages，提供用量记录、类型化输出和显式降级。[适配器](backend/app/llm/llm.py) · [模拟 SDK 测试](tests/test_llm.py) |
| 检索与知识访问 | 将英文 Wikivoyage 章节分块保存在本地 `.npz` 索引中，使用余弦向量检索、目的地过滤，以及嵌入不可用时的词项重合回退。[检索](backend/app/rag/knowledge.py) · [索引构建](scripts/build_index.py) |
| 有边界的 MCP 工具调用 | 通过模型原生工具调用和本地 stdio MCP 客户端/服务端，访问 Geoapify 搜索与详情接口。工具白名单、模式校验、作用域检查及调用次数限制约束执行范围。[节点](backend/app/places/place_resolution.py) · [客户端](backend/app/places/places_mcp_client.py) · [测试](tests/test_place_resolution.py) |
| 结构化行程与修改 | 稳定的日期条目、活动和证据 ID，配合作用域替换、保留约束、校验及乐观版本检查。[修改逻辑](backend/app/planning/revision.py) · [校验器](backend/app/planning/plan_validation.py) · [版本存储](backend/app/planning/plan_store.py) |
| 执行轨迹与预算 | JSON/JSONL 轨迹记录工具和模型用量、错误、截止时间、调用限制及输出 token 预留量。[运行时](backend/app/runtime/execution.py) · [轨迹](backend/app/runtime/trajectory.py) · [测试](tests/test_trajectory.py) |

## 系统架构

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI chat and plan APIs]
    API --> State[Conversation state and task preparation]
    State --> Planner[Unified planning and revision workflow]
    Planner --> RAG[Local Wikivoyage retrieval]
    Planner --> LLM[OpenAI or Anthropic adapter]
    Planner --> Places[Optional bounded place node]
    Places --> MCP[Local stdio MCP server]
    MCP --> Geo[Geoapify search and details]
    Planner --> Validate[Validate and commit plan version]
    Validate --> Store[In-memory plan store]
    Validate --> UI
    Planner --> Trace[Execution budgets and JSON trajectories]
```

创建与修改复用分析、生成和校验能力。规范化规划状态与多语言展示分离。本地检索和模拟交通使用工具注册表；MCP 已用于可选地点解析，并未覆盖所有工具。

## 快速启动

使用 Python 3.12，与此前被跟踪的开发环境一致。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
uvicorn backend.app.main:app --reload
```

在另一个终端执行：

```bash
source .venv/bin/activate
streamlit run frontend/streamlit_app.py
```

API 地址：`http://127.0.0.1:8000`；交互式文档：`/docs`。

- 在 `.env` 中选择 `LLM_PROVIDER=openai` 或 `anthropic`，并设置所选供应商的密钥和模型：`OPENAI_API_KEY` / `OPENAI_MODEL` 或 `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`。OpenAI 必须显式指定账户可用的模型。
- 未配置密钥时，工作流返回显式降级内容及标记为 `needs_verification` 的占位活动；这些内容不是真实模型生成的旅行建议。
- 可选地点解析除模型配置外，还需要 `ENABLE_PLACE_RESOLUTION=true` 和 `GEOAPIFY_API_KEY`。真实模型与地理服务调用可能消耗付费额度。详见 [MCP 配置](docs/place_resolution.md)。
- 运行限制包括 `RUN_TIMEOUT_SECONDS`、`RUN_MAX_LLM_CALLS`、`RUN_MAX_TOOL_CALLS` 和 `RUN_MAX_OUTPUT_TOKENS`。默认值与网络设置见 [.env.example](.env.example)。

单独构建知识索引：

```bash
python scripts/build_index.py
```

该命令获取 Wikivoyage 内容，并在需要时下载嵌入模型，不属于离线冒烟测试。生成的 `data/knowledge_index.npz` 已被忽略；索引不存在时，检索不会返回语料结果。来源 URL 会保留用于署名，构建脚本标明 Wikivoyage 内容采用 CC BY-SA。再分发内容时，应保留适用的署名与许可条款。

## 对话与行程修改示例

提交初始请求（已配置的模型可能产生 API 费用）：

```bash
curl -sS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"计划三日巴黎游 美食 文化 时尚"}'
```

使用返回的 `conversation_id` 继续对话，例如“第二天下午换成购物，晚餐保留”。工作流可能在生成计划前询问缺失信息。已有计划后，如需精确指定修改目标，可使用响应中的 ID 和版本：

```json
{
  "conversation_id": "existing-conversation-id",
  "message": "Replace the selected activity",
  "expected_plan_version": 1,
  "revision": {
    "base_plan_id": "existing-plan-id",
    "base_version": 1,
    "changes": [
      {
        "action": "replace",
        "activity_ids": ["existing-activity-id"],
        "category": "shopping",
        "requirements": "Keep the afternoon light"
      }
    ],
    "preserve_activity_ids": ["existing-dinner-id"]
  }
}
```

将示例 ID 和版本号替换为实际值，并发送至 `POST /chat`。未受影响的活动会保留，有效修改提交为新版本。过期版本返回 `409`，无效计划返回 `422`，运行预算耗尽返回 `503`。通过 `GET /plans/{plan_id}` 或 `?version=1` 读取规范化计划。`POST /plan` 也接受结构化旅行请求，模式定义见 `/docs`。

## 测试与评估

依赖已安装时，可执行以下离线检查：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:capture -q tests
python -m scripts.eval_scenarios --mode offline
python -m scripts.test_places --discover
```

测试 fixture 禁用真实供应商凭据和嵌入模型下载。离线场景使用合成证据与规则回退；MCP 工具发现通过本地 SDK/子进程握手完成，不调用外部服务。这些检查验证行为和协议集成，不验证实时旅行事实或模型质量。本文不声称当前测试通过数量或性能提升。

对于单独构建的语料，`python scripts/eval_retrieval.py --k 5` 按查询难度报告目的地召回率；该命令可能加载或下载嵌入模型。[场景 fixture](evals/scenarios/core.json) 和[评估指南](docs/scenario_evaluation.md)说明了多轮断言。真实服务脚本需要凭据且可能计费，离线结果不能证明真实服务验证成功。

## 技术文档

- [现行架构与修改契约](docs/current_architecture.md)
- [地点解析、配置与验证](docs/place_resolution.md)
- [MCP 流程讲解](docs/mcp_walkthrough.md)
- [场景评估](docs/scenario_evaluation.md)
- [目录说明](docs/directory_structure.md)

[V4 设计](SPEC_V4.md)与 [V5 设计](SPEC_V5.md)仅提供历史背景，不作为当前实现契约。旧版仅支持 Anthropic 的 agent 不是 HTTP 规划入口。

## 当前限制

- 会话与计划版本存于单进程内存；重启会丢失历史，多工作进程之间不共享状态。落盘轨迹用于诊断，不提供执行恢复。
- 检索使用预构建的本地索引。SQLite 知识存储、BM25/RRF 混合检索和 LangChain 集成不属于此版本；尚未实现全局 LangGraph 或多 agent 编排。
- 交通与人工维护的费用估算不是实时价格或班次。未知的行程细节仍保持未知；结构与引用检查不能证明事实蕴含、营业时间、预约可用性或旅行可行性。
- MCP 仅为数量受限的新活动补充供应商提供的地点记录。无法解析的地点会显式呈现；地点记录不意味着活动事实已被确认。尚未实现外部写入与预订。
- 预算是协作式调用准入限制，不是 CPU 强制取消机制，也不保证严格的金额上限。翻译可能需要额外的模型调用。
- 即使凭据字段已脱敏，轨迹仍包含用户消息和证据。请将 `.env`、生成的轨迹及评估输出保持为私有内容，只发布经过审阅和脱敏的示例。
