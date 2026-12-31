# Common/verification.py
"""Corrective RAG 的证据充分性判定（纯逻辑，可单测）。

verifier 节点负责调 LLM 拿原始输出，本模块只做解析与决策：
- parse_verdict: 从 LLM 文本里稳健地抽出 {sufficient, missing, rewritten_query}
- decide_next: 结合已重试轮次决定去 final 还是再检索一轮，杜绝死循环
"""
import json
import re
from typing import Optional

MAX_VERIFY_ROUNDS = 2


def parse_verdict(text: str) -> dict:
    """解析裁判 LLM 的输出；解析失败时 fail-open（视为充分），不阻塞回答。"""
    fallback = {"sufficient": True, "missing": "", "rewritten_query": ""}
    if not text:
        return fallback
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return fallback
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    return {
        "sufficient": bool(data.get("sufficient", True)),
        "missing": str(data.get("missing", "") or ""),
        "rewritten_query": str(data.get("rewritten_query", "") or ""),
    }


def decide_next(verdict: dict, rounds_done: int,
                max_rounds: int = MAX_VERIFY_ROUNDS) -> str:
    """返回 'final_agent' 或 'corrective_retrieval'。"""
    if verdict.get("sufficient", True):
        return "final_agent"
    if rounds_done >= max_rounds:
        return "final_agent"  # 轮次耗尽，带证据缺口说明去整合，不再循环
    if not verdict.get("rewritten_query"):
        return "final_agent"  # 没有可执行的改写查询，循环无意义
    return "corrective_retrieval"


def build_judge_prompt(user_question: str, expert_info: str) -> str:
    return (
        "你是证据充分性裁判。判断下面的专家信息是否足以回答用户问题。\n"
        "只输出 JSON，不要其他文字，格式："
        '{"sufficient": true/false, "missing": "缺什么证据", '
        '"rewritten_query": "若不足，给出一个更适合教材检索的改写查询"}\n'
        "判断标准：信息与问题直接相关且能支撑结论为 sufficient=true；"
        "信息为空、跑题或只有泛泛而谈为 false。\n\n"
        f"用户问题：{user_question}\n\n专家信息：\n{expert_info[:4000]}"
    )
