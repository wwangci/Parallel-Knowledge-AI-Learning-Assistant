import asyncio
import os
import re
import sys
from pathlib import Path
import operator
from typing_extensions import TypedDict
from typing import Annotated, List, Literal

current_file_dir = Path(__file__).parent
sys.path.insert(0, str(current_file_dir))
from pydantic import BaseModel, Field, field_validator
from langchain_core.messages import SystemMessage, HumanMessage, AIMessageChunk, AIMessage
from langgraph.graph import StateGraph, START, END, add_messages
from Concept_Agent.llm import concept_node
from Learning_Path_Agent.llm import path_node
from QA_Agent.llm import qa_node
from Knowledge_Graph_Agent.llm import knowledge_graph_node
from Common.llm import llm, llm_router
from Common.verification import build_judge_prompt, decide_next, parse_verdict, MAX_VERIFY_ROUNDS
from Common.stream_events import emit_event, split_content


def emit(event_type: str, content: str):
    """向 SSE 事件总线发事件（token=<redacted> Common.stream_events。"""
    emit_event(event_type, content)


# ===================================================
# 结构化 RoutingDecision
# ===================================================
class RoutingDecision(BaseModel):
    target_agents: List[
        Literal["concept_agent", "learning_path_agent", "qa_agent", "knowledge_graph_agent", "final_agent"]] = Field(
        description="根据用户问题，规划需要按顺序执行的专家agent列表。'concept_agent'负责信息检索、概念解释与综合分析。列表最后一个必须是 'final_agent'。",
        min_length=1
    )
    reason: str = Field(description="做出此规划的原因分析")

    @field_validator('target_agents')
    @classmethod
    def validate_plan_ends_with_final(cls, v):
        if v and v[-1] != 'final_agent':
            v.append('final_agent')
        return v


# ===================================================
# 全局状态结构
# ===================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_question: str  # 原始用户问题，入口写入，各节点只读，避免从 messages 猜
    concept: Annotated[str, operator.add]
    learning_path: Annotated[str, operator.add]
    qa: Annotated[str, operator.add]
    knowledge_graph: Annotated[str, operator.add]
    final_answer: Annotated[list, add_messages]
    agent_plan: List[str]
    next_step: str
    user_id: str  # 会话隔离：写入/读取薄弱点统一用它
    weakness_topics: str  # 已知薄弱点主题（入口注入，供学习路径个性化）
    verify_rounds: int  # corrective RAG 已重试轮次
    corrective_context: Annotated[str, operator.add]  # 二次检索补回的证据
    evidence_note: str  # verifier 的证据缺口说明
    _rewritten_query: str  # verifier 给出的改写查询
    expert_streamed: Annotated[list, operator.add]  # 已流式外发的专家字段，防透传重复


# ===================================================
# 路由 Prompt (强化边界，明确禁止对比问题调用图谱)
# ===================================================
Routing_Prompt = """
你是一个计算机科学学习助手的高级路由器。你的核心任务是**一次性深度分析用户问题，规划出完成解答所需调用的所有专家Agent**。
专家Agent职责：
1. **concept_agent**：检索知识库并综合解释信息、概念、原理、现状（例如：“什么是并行程序设计？”，“CUDA的原理是什么？”）。
2. **learning_path_agent**：规划学习路径、步骤、资源（例如：“如何学习MPI？”，“给个CUDA入门路线”）。
3. **qa_agent**：处理开放分析、故障排查、教材外与模糊问题（例如：“CUDA和OpenMP哪个前景好？”，“MPI程序卡住怎么排查？”，“多线程死锁怎么定位？”，“教材里讲量子计算吗？”，“那个东西为什么慢？”）。此类问题通常只需深度分析，**不需要图谱**。
4. **knowledge_graph_agent**：**仅当**用户**明确要求生成思维导图或知识图谱**时调用（例如:"生成OpenMP的知识图谱"，"画出并行计算的结构图"）。对比、分析、解释类问题**绝对禁止**调用此Agent。
5. **final_agent**：所有信息收集完毕后，进行最终整合与总结。
**规划逻辑**：
- 询问概念、原理 -> `['concept_agent', 'final_agent']`
- 询问概念并要求学习路线 -> `['concept_agent', 'learning_path_agent', 'final_agent']`
- 一切比较、区别、取舍、选型、前景、分析、讨论类问题（无论教材内概念对比还是开放评价，如“CUDA和OpenMP有什么区别”“静态调度和动态调度有什么区别”） -> `['qa_agent', 'final_agent']` （**注意：此类问题严禁调用knowledge_graph_agent**）
- 故障排查（卡住、死锁、结果错误、怎么排查/定位/改） -> `['qa_agent', 'final_agent']`
- 教材外问题（问教材有没有讲某内容、最新技术、作者观点）或指代不明的模糊问题 -> `['qa_agent', 'final_agent']`
- 明确要求知识图谱、思维导图 -> `['knowledge_graph_agent', 'final_agent']`
- 询问包含什么知识点，且需要图谱展示结构 -> `['concept_agent','knowledge_graph_agent', 'final_agent']`
- 默认 -> `['concept_agent', 'final_agent']`
请根据以下用户问题，输出规划决策。
用户问题：{user_input}
"""


def build_routing_prompt(state: AgentState):
    user_input = state.get("user_question", "")
    if not user_input and state.get("messages"):
        last_msg = state["messages"][-1]
        user_input = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
    return Routing_Prompt.format(user_input=user_input)


# ===================================================
# 路由节点
# ===================================================
async def route_node(state: AgentState):
    prompt = build_routing_prompt(state)
    chain = llm_router.with_structured_output(RoutingDecision)
    try:
        result = await chain.ainvoke(prompt)
        if not result.target_agents:
            raise ValueError("Empty agent plan")
        if result.target_agents[-1] != "final_agent":
            result.target_agents.append("final_agent")
    except Exception as e:
        print(f"[Router Error] {e}, using default plan")
        result = RoutingDecision(
            target_agents=["concept_agent", "final_agent"],
            reason=f"路由异常，使用默认规划。原始错误: {str(e)}"
        )
    emit("progress", f"意图分析完成，执行规划: {result.target_agents}")
    events = []
    events.append({"type": "think", "content": f"意图分析: {result.reason}"})
    events.append({"type": "think", "content": f"执行规划: {result.target_agents}"})
    immediate_next_step = result.target_agents[0] if result.target_agents else "final_agent"
    return {
        "agent_plan": result.target_agents,
        "next_step": immediate_next_step,
        "_custom_events": events
    }


# ===================================================
# 决策辅助节点
# ===================================================
async def plan_dispatcher(state: AgentState):
    agent_plan = state.get("agent_plan", [])
    if not agent_plan:
        return {
            "next_step": "final_agent",
            "_custom_events": [{"type": "think", "content": "规划执行完毕，进入最终整合。"}]
        }
    next_agent = agent_plan.pop(0)
    if next_agent != "final_agent":
        emit("progress", f"正在执行 {next_agent} …")
    return {
        "agent_plan": agent_plan,
        "next_step": next_agent,
        "_custom_events": [{"type": "think", "content": f"调度执行: {next_agent}"}]
    }


# ===================================================
# 最终整合节点 (核心优化：动态构建Prompt，摒弃僵化格式)
# ===================================================
async def final_agent(state: AgentState):
    print("=== final_agent 被调用 ===")
    concept = state.get("concept", "")
    learning_path = state.get("learning_path", "")
    qa = state.get("qa", "")
    knowledge_graph_data = state.get("knowledge_graph", "")
    # 检测图谱是否真正包含了有效输出
    has_graph = knowledge_graph_data and "/graphs/" in knowledge_graph_data
    user_question = state.get("user_question") or "未知问题"
    # 动态组装已被调用的专家信息，未调用的专家绝不出现在最终Prompt中
    expert_sections = []
    if concept:
        expert_sections.append(f"**信息综合**:\n{concept}")
    if learning_path:
        expert_sections.append(f"**学习路径**:\n{learning_path}")
    if qa:
        expert_sections.append(f"**深度分析**:\n{qa}")
    if has_graph:
        # 去掉图谱节点自带的图片 markdown：图片由 final 末尾代码统一追加
        # 绝对地址版本，否则 LLM 复制一份 + 代码追加一份，回答里出现两张图
        kg_text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", knowledge_graph_data).strip()
        expert_sections.append(f"**知识图谱**:\n{kg_text}")
    expert_info = "\n\n".join(expert_sections) if expert_sections else "无可用专家信息"
    corrective = state.get("corrective_context", "")
    if corrective:
        expert_info += f"\n\n**补充检索证据**:\n{corrective}"
    evidence_note = state.get("evidence_note", "")
    # 单专家透传：只有一个专家产出且无图谱时直接流式输出其内容，
    # 省掉一次 final 合成 LLM 调用（首字延迟与成本都降）
    field_values = [("concept", concept), ("learning_path", learning_path),
                    ("qa", qa)]
    non_empty = [(f, v) for f, v in field_values if v and v.strip()]
    streamed_fields = state.get("expert_streamed") or []
    if len(non_empty) == 1 and not has_graph and not corrective:
        field_name, raw = non_empty[0]
        content = raw.strip()
        if field_name in streamed_fields:
            # 专家生成时已逐 token 外发，透传不再分片重发（防重复）
            emit("progress", "单专家回答已流式输出完成")
        else:
            emit("progress", "单专家直达，流式输出中 …")
            for piece in split_content(content):
                emit("token", piece)
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.05)  # 等事件总线投递完，避免丢尾
        return {"final_answer": [AIMessage(content=content)],
                "_custom_events": [{"type": "normal", "content": content}]}
    # 专家已流式外发但需 corrective/多专家合成：只补充不重复上文
    already_streamed = bool(streamed_fields)
    final_prompt = f"""你是最终整合代理。根据原始问题和已调用的专家信息，生成综合回答。
原始问题：{user_question}
已调用的专家输出：
{expert_info}
---
**你的任务**：
1. 以原始问题为核心，自然融合以上已提供的专家信息，给出完整、准确的回答。
2. **请根据实际提供的信息灵活组织回答结构**，不要使用固定的格式或标题（如“概念解析”、“图谱解析”等），除非对应的信息确实存在。
3. **严格遵循**：如果上面没有提供知识图谱的信息，**绝对不要**在回答中提及或生成关于知识图谱、思维导图、节点关系、三元组的内容！
4. 如果上面提供了知识图谱信息，请用简洁的列表解析图谱中的关键节点和核心关系含义，帮助用户看懂图谱，**严禁输出**图谱构建流程、本体设计、图数据库查询等工程细节。
5. 在回答末尾，使用"### 下一步建议"标题，提供1-2个基于当前主题的进一步学习或探索建议。
"""
    if evidence_note:
        final_prompt += f"\n注意：现有证据仍有缺口（{evidence_note}），回答时请明确说明哪些部分证据不足，不要编造。"
    if already_streamed:
        final_prompt += ("\n注意：专家初步回答已流式展示给用户，你的输出只写补充与修正部分"
                         "（以「补充说明：」开头），不要重复上文内容。")
    # 真流式：token 逐个经 custom stream 推给 FastAPI，不再等全文生成完
    emit("progress", "正在整合专家信息并生成回答 …")
    parts = []
    async for chunk in llm.astream([SystemMessage(content=final_prompt)]):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if piece:
            parts.append(piece)
            emit("token", piece)
    content = "".join(parts)
    if already_streamed and len(non_empty) == 1:
        content = non_empty[0][1].strip() + "\n\n" + content
    # 图谱图片链接由代码确定性追加，不依赖 LLM 在合成时保留 markdown：
    # 图谱节点返回相对路径 /graphs/xxx.png，OpenWebUI 在 8080 端口解析不了，
    # 必须拼成后端 8000 的绝对地址（可用 GRAPH_PUBLIC_BASE 环境变量覆盖）。
    if has_graph:
        m = re.search(r"/graphs/[^\s)\"]+\.png", knowledge_graph_data)
        if m and m.group(0) not in content:
            base = os.getenv("GRAPH_PUBLIC_BASE", "http://localhost:8000").rstrip("/")
            img_md = f"\n\n![知识图谱]({base}{m.group(0)})\n"
            emit("token", img_md)
            content += img_md
    events = [{"type": "normal", "content": content}]
    return {"final_answer": [AIMessage(content=content)], "_custom_events": events}


# ===================================================
# Corrective RAG：证据裁判 + 二次检索（第 12 项）
# ===================================================
async def verifier_node(state: AgentState):
    """判断专家证据是否足以回答问题；不足且轮次未耗尽则去二次检索。"""
    expert_info = "\n\n".join(
        s for s in [state.get("concept", ""), state.get("learning_path", ""),
                    state.get("qa", ""), state.get("corrective_context", "")]
        if s and s.strip())
    rounds = state.get("verify_rounds", 0)
    if not expert_info.strip():
        verdict = {"sufficient": False, "missing": "无任何专家证据",
                   "rewritten_query": state.get("user_question", "")}
    else:
        try:
            judge = await llm_router.ainvoke(
                build_judge_prompt(state.get("user_question", ""), expert_info))
            verdict = parse_verdict(judge.content if hasattr(judge, "content") else str(judge))
        except Exception as e:
            print(f"[Verifier Error] {e}, fail-open")
            verdict = {"sufficient": True, "missing": "", "rewritten_query": ""}
    next_step = decide_next(verdict, rounds, MAX_VERIFY_ROUNDS)
    if next_step == "corrective_retrieval":
        emit("progress", f"证据不足（{verdict['missing']}），改写查询二次检索 …")
    return {
        "next_step": next_step,
        "evidence_note": "" if verdict["sufficient"] else verdict["missing"],
        "_rewritten_query": verdict["rewritten_query"],
        "_custom_events": [{"type": "think",
                            "content": f"证据裁判: sufficient={verdict['sufficient']} rounds={rounds}"}],
    }


async def corrective_retrieval_node(state: AgentState):
    """用改写后的查询二次检索教材，把证据追加进 corrective_context。"""
    query = state.get("_rewritten_query") or state.get("user_question", "")
    rounds = state.get("verify_rounds", 0) + 1
    try:
        from Rag_Agent.Rag_Node import rag_search
        from Common.citations import format_doc_with_citation
        docs = rag_search(query, top_k=4)
        evidence = "\n\n".join(
            format_doc_with_citation(d, i + 1) for i, d in enumerate(docs))
        if not evidence:
            evidence = f"（二次检索「{query}」仍无相关教材片段）"
    except Exception as e:
        evidence = f"（二次检索失败: {e}）"
    emit("progress", f"二次检索完成（第 {rounds} 轮）")
    return {
        "corrective_context": evidence + "\n",
        "verify_rounds": rounds,
        "next_step": "verifier",
        "_custom_events": [{"type": "think", "content": f"corrective 第 {rounds} 轮: {query}"}],
    }


# ===================================================
# 普通聊天 or 计算机科学相关？
# ===================================================
async def normal_router_agent(state: AgentState):
    if not state.get("messages"):
        return {"next_step": "__end__"}
    last = state["messages"][-1]
    user_text = state.get("user_question") or (last.content if hasattr(last, "content") else str(last))
    judge_prompt = SystemMessage(content=(
        "判断以下内容是否属于计算机科学领域（包括并行计算、计算机体系结构、编程语言、编译原理、形式语言与自动机、算法、数据结构、软件工程等）。"
        "如果是计算机科学相关问题，请回答 'cs'；如果不是（如日常聊天、天气、新闻等），请回答 'no'。"
    ))
    judge = await llm_router.ainvoke([judge_prompt, HumanMessage(content=user_text)])
    if "cs" in judge.content.lower():
        return {"next_step": "router"}
    else:
        # 闲聊分支：token 直通 custom stream，同时把全文写入 final_answer，
        # 与 FastAPI 只消费 final_answer 的协议对齐，不再空响应
        parts = []
        async for chunk in llm.astream([HumanMessage(content=user_text)]):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                parts.append(chunk.content)
                emit("token", chunk.content)
        content = "".join(parts)
        return {"next_step": "__end__",
                "final_answer": [AIMessage(content=content)],
                "_custom_events": [{"type": "normal", "content": content}]}


# ===================================================
# 构建 Graph
# ===================================================
graph_builder = StateGraph(AgentState)
graph_builder.add_node("normal_router_agent", normal_router_agent)
graph_builder.add_node("router", route_node)
graph_builder.add_node("plan_dispatcher", plan_dispatcher)
graph_builder.add_node("concept_agent", concept_node)
graph_builder.add_node("learning_path_agent", path_node)
graph_builder.add_node("qa_agent", qa_node)
graph_builder.add_node("knowledge_graph_agent", knowledge_graph_node)
graph_builder.add_node("final_agent", final_agent)
graph_builder.add_node("verifier", verifier_node)
graph_builder.add_node("corrective_retrieval", corrective_retrieval_node)
graph_builder.add_edge(START, "normal_router_agent")
graph_builder.add_conditional_edges(
    "normal_router_agent",
    lambda s: s.get("next_step", "__end__"),
    {"router": "router", "__end__": END},
)
graph_builder.add_edge("router", "plan_dispatcher")
graph_builder.add_conditional_edges(
    "plan_dispatcher",
    lambda s: s.get("next_step", "final_agent"),
    {
        "concept_agent": "concept_agent",
        "learning_path_agent": "learning_path_agent",
        "qa_agent": "qa_agent",
        "knowledge_graph_agent": "knowledge_graph_agent",
        # 专家跑完先过证据裁判，再决定整合还是二次检索
        "final_agent": "verifier",
        "__end__": END,
    },
)
graph_builder.add_conditional_edges(
    "verifier",
    lambda s: s.get("next_step", "final_agent"),
    {"final_agent": "final_agent", "corrective_retrieval": "corrective_retrieval"},
)
graph_builder.add_edge("corrective_retrieval", "verifier")
for ag in ["concept_agent", "learning_path_agent", "qa_agent", "knowledge_graph_agent"]:
    graph_builder.add_edge(ag, "plan_dispatcher")
graph_builder.add_edge("final_agent", END)
graph = graph_builder.compile()
__all__ = ["graph"]