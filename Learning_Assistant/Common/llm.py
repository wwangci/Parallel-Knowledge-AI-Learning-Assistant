"""LLM 实例：接口与 v1 保持一致（llm / llm_router / llm_chart），
但密钥与模型全部来自环境变量（见 Common/config.py 与 .env.example）。

注意：流式逐 token 输出取决于上游 API 是否真流式返回；
若中转 API 整段返回，答案会整段到达（系统以进度事件兜底）。
"""
from langchain_openai import ChatOpenAI

from Common.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_CHART_MODEL,
    LLM_MODEL,
    LLM_ROUTER_MODEL,
    LLM_ROUTER_TEMPERATURE,
    LLM_TEMPERATURE,
)

if not LLM_API_KEY:
    raise RuntimeError(
        "未设置 LLM_API_KEY（或 OPENAI_API_KEY）。"
        "请复制 .env.example 为 .env 并填入自己的密钥，或 export 环境变量。"
    )


def _make(model: str, temperature: float) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
    )


# 主模型：概念解释 / QA / 学习路径 / 汇总等
llm = _make(LLM_MODEL, LLM_TEMPERATURE)
# 路由与裁判：结构化输出、低温求稳
llm_router = _make(LLM_ROUTER_MODEL, LLM_ROUTER_TEMPERATURE)
# 知识图谱结构化抽取
llm_chart = _make(LLM_CHART_MODEL, 0)
