# Common/session_memory.py
"""会话隔离与滚动摘要（纯逻辑，可单测）。

Open WebUI 每轮都会把完整 messages 历史发过来，所以隔离的正确做法是
无状态地按请求处理：只取本请求的历史，旧轮次压成摘要、近轮次保留原文，
不同 user_id / chat_id 之间天然不串话，不依赖服务端全局状态。
摘要为抽取式（截取每轮要点），不额外调用 LLM、不花余额。
"""
from typing import List, Tuple

MAX_RECENT_TURNS = 6      # 保留原文的最近轮数（一问一答算一轮）
SUMMARY_CHAR_BUDGET = 800  # 摘要总长上限


def split_history(messages: list) -> Tuple[list, str]:
    """从 OpenAI 格式 messages 中拆出 (历史轮次, 本轮用户问题)。

    历史轮次为 [(role, content), ...]，不含最后一条 user 消息；
    system 消息丢弃（各节点有自己的 system prompt）。
    """
    cleaned = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        cleaned.append((role, content.strip()))
    if not cleaned:
        return [], ""
    if cleaned[-1][0] == "user":
        return cleaned[:-1], cleaned[-1][1]
    return cleaned, ""


def summarize_turns(turns: list, budget: int = SUMMARY_CHAR_BUDGET) -> str:
    """把旧轮次压成一段抽取式摘要。"""
    lines = []
    total = 0
    for role, content in turns:
        snippet = content.replace("\n", " ")[:120]
        line = f"{'用户' if role == 'user' else '助手'}: {snippet}"
        if total + len(line) > budget:
            lines.append("…（更早对话已省略）")
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


def build_context(history: list, max_recent: int = MAX_RECENT_TURNS) -> Tuple[str, list]:
    """返回 (旧对话摘要, 最近轮次原文列表)。"""
    recent_count = max_recent * 2
    if len(history) <= recent_count:
        return "", list(history)
    old, recent = history[:-recent_count], history[-recent_count:]
    return summarize_turns(old), recent


def extract_user_id(body: dict) -> str:
    """统一 user_id 来源：body.user.id -> body.user_id -> default_user。"""
    if isinstance(body, dict):
        user = body.get("user")
        if isinstance(user, dict) and user.get("id"):
            return str(user["id"])
        if body.get("user_id"):
            return str(body["user_id"])
    return "default_user"
