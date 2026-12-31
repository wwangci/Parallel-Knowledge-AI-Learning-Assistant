# 并行计算 AI 学习助手（Parallel Knowledge AI Learning Assistant）

基于《并行计算导论》教材的个性化学习助手：LangGraph 多专家编排 + 混合检索 RAG + 概念掌握度追踪，FastAPI 提供 OpenAI 兼容接口，Open WebUI 做前端。本仓库是毕业设计 v1 经系统性改造后的 v2：修复隐藏 bug、重做检索与薄弱点系统、补齐评测体系，每项改进都有消融数字。完整过程见 [`notes/项目全记录-20261229.md`](notes/项目全记录-20261229.md)，5 分钟版见 [`notes/项目简洁版总结.md`](notes/项目简洁版总结.md)。

## 架构

```mermaid
flowchart TD
    UI[Open WebUI] -->|OpenAI 兼容 SSE| API[FastAPI fastapi_server.py]
    API --> Router[路由 llm_router 结构化决策]
    Router --> Concept[概念解释专家 ReAct]
    Router --> QA[对比问答专家 ReAct]
    Router --> Path[学习路径专家]
    Router --> KG[知识图谱专家]
    Concept --> RAG[混合检索: bge-m3 向量 + BM25 → RRF → bge-reranker-v2-m3 精排]
    QA --> RAG
    RAG --> Verifier[证据裁判 verifier<br/>不足则改写查询二次检索, 最多 2 轮]
    Verifier --> Final[汇总 final_agent<br/>引用标注章节/页码]
    Path --> Final
    KG --> Final
    Final --> UI
    API --> Mastery[概念掌握度账本 SQLite<br/>91 概念 / 102 先修边]
    Mastery --> Path
    API --> Quiz[测验: 出题/判分/更新账本]
    API --> Exp[实验 Agent: 生成 OpenMP 代码<br/>安全检查 → Docker 沙箱测加速比]
    MCP[MCP Server 只读工具] --> RAG
    MCP --> Mastery
```

## 功能

- **多专家问答**：概念解释、对比分析、学习路径、知识图谱四类专家，路由准确率 93.75%（48 题评测集）
- **可信检索**：向量 + BM25 混合召回、RRF 融合、中文精排；答案引用标注教材章节与页码；证据不足时自动改写查询二次检索，仍不足则明示缺口、教材外内容显式标注
- **概念掌握度**：预置 91 个对齐教材的概念与 102 条先修边；提问是弱信号（封顶 0.75）、测验答对是强信号（才能进"已掌握"）、14 天半衰期遗忘衰减进待复习列表；没问过是"未探索"，不判薄弱
- **测验闭环**：薄弱概念出题 / 全章节摸底，选择题规则判分、简答 LLM 判分带降级，结果回写掌握度账本
- **实验 Agent**：LLM 生成 OpenMP/MPI 代码，静态安全检查后进 Docker 沙箱（无网络、限内存/CPU）跑 1/2/4/8 线程，正确性校验 + 加速比/效率表，失败自动修复最多 3 轮
- **交互图谱**：ECharts 力导向图，91 节点按掌握度四色渲染，可拖拽、搜索、点击看详情
- **MCP Server**：只读暴露 `search_textbook` / `get_concept` / `get_weakness` 三个工具，已在 Codex 中真实调用验证
- **流式输出**：自建事件总线逐 token 外发专家回答；进度事件默认不进前端（`SHOW_PROGRESS=1` 可开调试）。注：逐字效果取决于上游 LLM API 是否真流式返回，中转 API 整段返回时答案整段到达

## 评测结果

48 题评测集（概念 16 / 对比 12 / 故障排查 8 / 学习路径 6 / 图谱 1 / 教材外 3 / 模糊 2），逐题标注 gold 片段，6 题教材无覆盖单独处理。消融逐组只改一个变量：

| 组别 | 方法 | Hit@5 | MRR |
|---|---|---:|---:|
| B | 纯向量（英文 embedding） | 13.5% | 0.066 |
| C | B + 英文精排 | 10.8% | 0.095 |
| D | 混合检索（+BM25+RRF） | 24.3% | 0.124 |
| E | D + 中文 embedding bge-m3 | 48.6% | 0.393 |
| G | E + 中文精排 bge-reranker-v2-m3 | **73.0%** | **0.550** |

注：Hit@5 为前 5 结果命中 gold 片段的题目比例（37 题有 gold）。pooling 补标修正后 D 为 45.9%/0.265；E/G 未做 pooling 可能仍低估；单人标注、无一致性检验，数字偏保守。最大一课：模型与语料的语言匹配比架构花活重要，embedding 与 reranker 缺一不可。

- **路由**：三轮 prompt 调参 81.25% → 77.08%（过拟合两道例外带偏整类对比题）→ **93.75%**（45/48）
- **延迟**：修复假流式后首个进度事件中位约 12.9s、正文首字中位 33.81s、总时长中位 34.6s（10 题）；正文首字受专家整段生成与上游 API 流式能力限制
- **实验 Agent**：真实 Docker 验收通过，OpenMP 矩阵乘法 1/2/4/8 线程加速比 1.00/1.83/1.75/1.43（容器 2 CPU 配额，4/8 线程超额订阅）
- **桩测试**：300+ 项（假 LLM 测纯逻辑），`eval/test_*.py`

评测脚本与说明见 [`eval/`](eval/)（`run_eval.py` 支持 retrieval / routing / latency 三种模式与基线矩阵）。

## 快速启动

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
bash start.sh          # 后端 http://127.0.0.1:8000，模型名 parallel-ai
bash openwebui/run_openwebui.sh   # Open WebUI http://localhost:8080，连接已预置
```

教材索引与数据库不进仓库（版权与体积）：自备教材 PDF 后用 `Learning_Assistant/rebuild_index.py` 建索引（默认 bge-m3，1205 片段带页码元数据），启动时 embedding 模型必须与索引一致，`start.sh` 已固化默认值。

## 环境变量

| 变量 | 说明 |
|---|---|
| `LLM_API_KEY` | LLM 密钥（兼容 `OPENAI_API_KEY`），只放本地 `.env` |
| `LLM_BASE_URL` | OpenAI 兼容接口地址 |
| `LLM_MODEL` | 主模型；`LLM_ROUTER_MODEL` / `LLM_CHART_MODEL` 可选，未设回退主模型 |
| `EMBED_MODEL_NAME` / `RERANKER_MODEL_NAME` | 检索模型，默认 bge-m3 / bge-reranker-v2-m3 |
| `SHOW_PROGRESS` | 设为 1 时前端显示进度行（调试/延迟评测用） |
| `HYBRID_SEARCH` | 设为 0 关闭混合检索（消融用） |

旧版 Open WebUI Pipelines 入口（`pipelines.py`）已弃用、不再随仓库分发，统一走 FastAPI 的 OpenAI 兼容接口。
