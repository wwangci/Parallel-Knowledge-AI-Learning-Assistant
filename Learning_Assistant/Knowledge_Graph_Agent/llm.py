# Knowledge_Graph_Agent/llm.py
import asyncio
from typing import Dict, Any
from Knowledge_Graph_Agent.tools import generate_knowledge_graph_core


async def knowledge_graph_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    纯函数节点：直接调用图谱生成逻辑，避免 Agent 冗余思考、幻觉JSON和截断长字符串。
    """
    query = state.get("user_question", "")
    if not query and state.get("messages"):
        last_msg = state["messages"][-1]
        query = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
    if not query:
        return {"knowledge_graph": ""}
    from Common.tools import emit_progress
    emit_progress("knowledge_graph_agent 正在生成知识图谱 …")
    loop = asyncio.get_event_loop()
    # 直接执行核心函数，返回的是 Markdown 格式的 URL 图片链接
    result_md = await loop.run_in_executor(None, generate_knowledge_graph_core, query)
    emit_progress("knowledge_graph_agent 完成")
    return {"knowledge_graph": result_md}