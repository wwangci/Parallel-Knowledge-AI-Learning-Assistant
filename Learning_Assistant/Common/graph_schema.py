# Common/graph_schema.py
"""知识图谱 LLM 输出的结构校验（纯逻辑，可单测）。

用 Pydantic 约束节点/边结构；校验失败抛 ValueError，
调用方据此把错误回喂给 LLM 做修复重试。
"""
import json
import re
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

NodeType = Literal["core", "sub_concept", "prerequisite", "application"]


class GraphNode(BaseModel):
    id: str
    type: NodeType = "sub_concept"

    @field_validator("id")
    @classmethod
    def _id_not_empty(cls, v: str) -> str:
        v = str(v).strip()
        if not v:
            raise ValueError("节点 id 不能为空")
        return v

    @field_validator("type", mode="before")
    @classmethod
    def _type_fallback(cls, v):
        # LLM 偶尔输出未知类型，降级为 sub_concept 而不是整图失败
        return v if v in ("core", "sub_concept", "prerequisite", "application") else "sub_concept"


class GraphEdge(BaseModel):
    source: str
    target: str
    label: str = ""


class GraphData(BaseModel):
    central_concept: str = ""
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)


def parse_graph_json(content: str, query: str) -> dict:
    """从 LLM 原始输出解析并校验图谱数据，返回普通 dict。

    - 剥离 ```json 代码围栏
    - 节点去重、截断到 15 个
    - 保证有 core 节点（没有则用 query 补）
    - 丢弃指向不存在节点的边
    解析/校验失败抛 ValueError，由调用方重试。
    """
    if not content or not content.strip():
        raise ValueError("LLM 输出为空")
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        text = brace.group(0)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON 解析失败: {e}") from e
    data = GraphData.model_validate(raw)  # 结构不对在这里抛 ValidationError

    seen = set()
    nodes = []
    for node in data.nodes:
        if node.id in seen:
            continue
        seen.add(node.id)
        nodes.append(node)
    nodes = nodes[:15]
    if not any(n.type == "core" for n in nodes):
        nodes.insert(0, GraphNode(id=query, type="core"))
        seen.add(query)
    node_ids = {n.id for n in nodes}
    edges = [e for e in data.edges if e.source in node_ids and e.target in node_ids]
    return {
        "central_concept": data.central_concept or query,
        "nodes": [n.model_dump() for n in nodes],
        "edges": [e.model_dump() for e in edges],
    }
