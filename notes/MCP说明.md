# MCP Server 说明（第 18 项）

把并行计算学习助手的三项只读能力以 [MCP](https://modelcontextprotocol.io) tool 形式暴露给 Claude Desktop、Cursor 等 MCP 客户端：教材 RAG 检索、预置概念表查询、概念掌握度薄弱摘要。这样在任意 MCP 客户端里提问时，模型能先查教材原文（带章节/页码引用）、查概念先修关系、看自己的薄弱点，再组织回答。

## 文件构成

| 文件 | 作用 |
|---|---|
| `mcp_server.py`（项目根） | 官方 MCP SDK `FastMCP` 注册三工具，stdio 传输；只负责注册与启动 |
| `Learning_Assistant/Common/mcp_tools.py` | 纯逻辑层：格式化、概念查询、薄弱摘要；不依赖 MCP SDK，可独立单测 |
| `eval/test_mcp_units.py` | 桩测试（假 search_fn + 临时 sqlite），无需 SDK/模型/API |

## 安装依赖

官方 MCP SDK（暂未写入 `requirements.txt`，主任务统一接入时补上）：

```bash
pip install "mcp>=1.0"
```

未安装时运行 `python mcp_server.py` 会打印上述安装提示并以非零码（2）退出，不抛 traceback；`python mcp_server.py --help` 在未安装时也可用。

教材检索还依赖项目原有环境（FAISS 索引、embedding/reranker 模型，见项目 README / requirements）。注意：**import 不加载模型**，首次调用 `search_textbook` 时才懒加载，第一次检索会明显慢一些，之后常驻内存。`get_concept` / `get_weakness` 不涉及模型，秒回。

## 客户端配置（stdio）

通用 `mcpServers` JSON，Claude Desktop（`claude_desktop_config.json`）与 Cursor（`.cursor/mcp.json`）格式一致。把下面两个占位路径换成你机器上的实际绝对路径：

```json
{
  "mcpServers": {
    "parallel-learning-assistant": {
      "command": "<Python 解释器绝对路径>",
      "args": ["<项目根绝对路径>/mcp_server.py"]
    }
  }
}
```

占位说明：

- `<Python 解释器绝对路径>`：装了 `mcp` SDK 和项目依赖的那个 Python。例如 Windows 上 `D:\\Anaconda3\\envs\\<环境名>\\python.exe`（JSON 里反斜杠要双写），或直接写 `python`（前提是客户端启动环境里 `python` 就指向该环境——不确定时写绝对路径最稳）。
- `<项目根绝对路径>`：`mcp_server.py` 所在目录，即项目根。例如 `D:\\Parallel_Knowledge_AI_Learning_Assistant\\Parallel_Knowledge_AI_Learning_Assistant`（以你实际合并后的目录为准，**注意别指到旧的中间层副本**）。
- 不需要配 `cwd`：`mcp_server.py` 按自身文件位置推导 `sys.path`（项目根 + `Learning_Assistant`，与 `fastapi_server.py` 一致），账本数据库默认 `Learning_Assistant/db/conversations.db` 也是按文件位置推导。
- Windows 中文输出乱码时可加 `"env": {"PYTHONIOENCODING": "utf-8"}`。

配置后重启客户端，在工具列表里应能看到 `parallel-learning-assistant` 下的三个工具。

## 工具清单

### `search_textbook(query, top_k=5)`

检索《并行计算导论》教材（dense + BM25 混合召回 + cross-encoder 精排，与主系统同一 `rag_search`）。

- 参数：`query` 检索问题或概念名；`top_k` 片段数，限幅 1–10，默认 5。
- 返回：结构化 dict，含 `count`、`results[]`（每条有 `citation` 引用头如 `【参考片段 1 | 第3章 并行计算性能评测 | 第 42 页 | book.pdf】`、`content` 正文、`metadata` 来源元数据 source/chapter/page），另有 `formatted_text` 为全部片段的拼接文本，方便整段引用。
- 空结果时 `count=0` 并给出友好提示（教材无相关内容，回答应标注为教材外补充）；检索异常（索引/模型未就绪）收敛为结构化 `error` 字段，不抛 traceback 给客户端。

### `get_concept(name)`

按概念 id、中文名或别名（英文不分大小写）查预置概念表（91 个概念），如 `amdahl-law`、`Amdahl定律`、`阿姆达尔` 三种问法等价。

- 返回：`id`、`name`、`chapter`（所属章节）、`aliases`（别名）、`prerequisites`（先修概念，含 id+名称+章节）、`successors`（后续概念，即以它为先修的概念）。
- 未找到时 `found=false` 并给出相近概念 `suggestions`，方便改问。

### `get_weakness(user_id)`

查询某用户的概念掌握度薄弱摘要。

- 参数：`user_id` 与主系统一致的用户标识。
- 返回：`coverage` / `coverage_percent`（覆盖率）、`explored_count` / `unexplored_count`（已探索/未探索数）、`weak_top5`（薄弱 Top5）、`watch`（待关注）、`mastered`（已掌握）、三态计数与已探索平均掌握度。条目含概念 id/名称/章节、衰减后分数 `mastery`、账本原值 `stored_mastery`、状态 `state`、提问次数。
- 分数口径与主系统一致：遗忘衰减后现值（半衰期 14 天，向基线 0.30 衰减，读取时计算）；<0.45 薄弱、≤0.75 待关注、>0.75 已掌握；账本无记录 = 未探索，绝不判薄弱。空账本返回全未探索的友好摘要。

## 安全边界

- **只读**：三个工具都不写任何数据。薄弱摘要以 sqlite `mode=ro` 打开账本——数据库文件不存在时不创建文件、无账本表时不建表（均有桩测试证明）；这里刻意不用 `mastery.fetch_mastery`，因为它会 `CREATE TABLE IF NOT EXISTS`，属于写操作。没有记录提问、测验判分等写工具，掌握度仍只由主系统更新。
- **无 key 暴露**：`mcp_tools.py` / `mcp_server.py` 不 import LLM 配置模块、不读 `.env`、不接触任何 API key；教材检索是本地 embedding + FAISS，不调用云端 API。
- **本地 stdio**：客户端以子进程方式启动，通过 stdin/stdout 通信，不监听网络端口、不对外提供服务；能调用工具的只有本机已配置的 MCP 客户端。注意 `get_weakness` 按 `user_id` 返回该用户学习数据——本机单用户场景无碍，若将来多用户共用一台机器，需意识到配置了此 Server 的客户端可查任意 `user_id`。
- **协议通道保护**：stdio 下 stdout 是 JSON-RPC 通道，RAG 层加载模型的 print 日志在检索期间被重定向到 stderr，不会污染协议（日志在客户端的 MCP 日志里仍可见）。

## 验证方法

1. 桩测试（不需 SDK/模型/API，假检索 + 临时数据库）：

   ```bash
   python eval/test_mcp_units.py   # 在项目工作区根目录执行
   ```

   覆盖：检索格式化与引用头、top_k 限幅、空结果/空查询/检索异常、概念按 id/中文名/别名查询与未找到建议、薄弱摘要三态与衰减与空账本、只读不建文件/不建表、无 SDK 提示逻辑、假 FastMCP 注册三工具。当前 48 项全过。

2. 命令行冒烟：

   ```bash
   python mcp_server.py --help   # 无 SDK 也应打印帮助，退出码 0
   python mcp_server.py          # 无 SDK：打印安装提示，退出码 2；有 SDK：进入 stdio 等待客户端（Ctrl+C 退出，终端无输出属正常）
   ```

3. 客户端联调：按上文配置后重启 Claude Desktop / Cursor，确认工具列表出现三工具，然后试问：
   - 「查一下教材里 Amdahl 定律怎么讲，标注章节页码」→ 应调用 `search_textbook`；
   - 「MPI 集合通信的先修概念是什么」→ 应调用 `get_concept`；
   - 「我（user_id 填你的）现在哪些概念最薄弱」→ 应调用 `get_weakness`。

4. 可选：用官方 MCP Inspector 单独调试（需 Node.js）：

   ```bash
   npx @modelcontextprotocol/inspector python <项目根绝对路径>/mcp_server.py
   ```

## 设计取舍

- **纯逻辑层与 SDK 层分离**：`mcp_tools.py` 不依赖 SDK，桩测试在无 SDK 环境也能跑；SDK 只在 `mcp_server.py` 启动时导入。
- **依赖注入**：`search_textbook_tool(..., search_fn=None)` 可注入假检索函数，测试不加载模型；真实 `rag_search` 懒加载且关掉其 import 期预热（`RAG_PRELOAD=0`），模型首次检索时按需加载。
- **结构化 dict 返回**：字段化结果方便客户端模型精确引用（页码、分数），`formatted_text` 兼顾整段粘贴引用；单片段正文上限 4000 字防响应撑爆。
- **未做**：写工具（记录提问/测验）、resources/prompts、HTTP/SSE 传输——本期只读 stdio 足够复试演示与日常使用，后续如需再扩展。
