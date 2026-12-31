# -*- coding: utf-8 -*-
"""
并行计算学习助手 MCP Server（第 18 项，stdio，只读）。

把教材 RAG 检索、预置概念表、概念掌握度账本以 MCP tool 形式暴露给
Claude Desktop / Cursor 等 MCP 客户端，逻辑全在 Common/mcp_tools.py，
本文件只负责注册与启动。

安全边界：
- 三个工具全部只读（检索/查表/只读账本），无任何写库工具；
- 不 import LLM/config，不读 API key；本地 stdio 通信，不开网络端口；
- import 本文件不加载模型，教材检索首次调用时才懒加载 embedding/reranker。

依赖官方 MCP SDK（未写入 requirements 前手动安装）：
    pip install "mcp>=1.0"
未安装时 main 打印安装提示并以非零码退出，不抛 traceback；--help 始终可用。

用法（MCP 客户端配置见 notes/MCP说明.md）：
    python mcp_server.py
"""
import argparse
import contextlib
import sys
from pathlib import Path

# ---------- 路径配置（与 fastapi_server.py 一致：项目根 + Learning_Assistant） ----------
PROJECT_ROOT = Path(__file__).resolve().parent
LEARNING_ASSISTANT_DIR = PROJECT_ROOT / "Learning_Assistant"
for _p in (str(PROJECT_ROOT), str(LEARNING_ASSISTANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Common import mcp_tools  # noqa: E402  纯逻辑层，import 不加载模型/不读 key

SERVER_NAME = "parallel-learning-assistant"
INSTALL_HINT = (
    "未安装官方 MCP SDK，无法启动 MCP Server。\n"
    "请在运行本服务的 Python 环境中执行：\n"
    '    pip install "mcp>=1.0"\n'
    "安装后重新运行：python mcp_server.py"
)


def missing_sdk_message() -> str:
    """SDK 缺失时的提示文案（独立成函数便于桩测试）。"""
    return INSTALL_HINT


def load_fastmcp():
    """导入官方 SDK 的服务器类，兼容 1.x 与 2.x；未安装返回 None。

    mcp 2.x 把 FastMCP 改名为 MCPServer（mcp.server.mcpserver），
    1.x 是 mcp.server.fastmcp.FastMCP。两者 tool() 装饰器与 run()
    接口一致，先试 2.x 再回退 1.x。
    """
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError:
        return None


def _call_with_stdout_to_stderr(fn, *args, **kwargs):
    """
    stdio 传输下 stdout 是 JSON-RPC 协议通道，任何 print 都会污染协议。
    RAG 层加载模型时会往 stdout 打印日志，故检索期间把 stdout 重定向到
    stderr（客户端日志里仍可见，协议不受影响）。
    """
    with contextlib.redirect_stdout(sys.stderr):
        return fn(*args, **kwargs)


def search_textbook(query: str, top_k: int = 5) -> dict:
    """检索《并行计算导论》教材，返回带章节/页码引用头的相关片段。

    参数 query 为检索问题或概念名；top_k 为片段数（1-10，默认 5）。
    结果为空时表示教材中无相关内容，回答时应明确标注为教材外补充。
    """
    return _call_with_stdout_to_stderr(
        mcp_tools.search_textbook_tool, query, top_k=top_k)


def get_concept(name: str) -> dict:
    """按概念 id、中文名或别名查询预置概念表。

    返回所属章节、先修概念、别名与后续概念（以它为先修的概念）；
    未找到时返回相近概念建议。
    """
    return mcp_tools.get_concept_tool(name)


def get_weakness(user_id: str) -> dict:
    """查询某用户的概念掌握度薄弱摘要（只读）。

    返回覆盖率、薄弱 Top5、待关注、已掌握与未探索计数，
    分数为遗忘衰减后现值；没问过的概念记为未探索，不判薄弱。
    """
    return mcp_tools.get_weakness_tool(user_id)


def build_server(fastmcp_cls=None):
    """构建 FastMCP 实例并注册三个只读工具；fastmcp_cls 可注入假类做桩测试。"""
    cls = fastmcp_cls if fastmcp_cls is not None else load_fastmcp()
    if cls is None:
        return None
    server = cls(SERVER_NAME)
    server.tool()(search_textbook)
    server.tool()(get_concept)
    server.tool()(get_weakness)
    return server


def main(argv=None, fastmcp_loader=None) -> int:
    """
    入口：--help 由 argparse 处理（无 SDK 也可用）；
    SDK 未安装时打印安装提示到 stderr 并返回非零码，不抛 traceback。
    fastmcp_loader 可注入（桩测试模拟无 SDK），默认 load_fastmcp。
    """
    parser = argparse.ArgumentParser(
        prog="mcp_server.py",
        description="并行计算学习助手 MCP Server（stdio，只读）："
                    "search_textbook / get_concept / get_weakness 三个工具。"
                    "由 MCP 客户端（Claude Desktop / Cursor 等）以子进程方式启动，"
                    "配置示例见 notes/MCP说明.md。")
    parser.parse_args(argv)

    loader = fastmcp_loader if fastmcp_loader is not None else load_fastmcp
    fastmcp_cls = loader()
    if fastmcp_cls is None:
        print(missing_sdk_message(), file=sys.stderr)
        return 2
    server = build_server(fastmcp_cls)
    server.run()  # 默认 stdio 传输
    return 0


if __name__ == "__main__":
    sys.exit(main())
