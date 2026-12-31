# Learning_Path_Agent/llm.py
import functools
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from Common.llm import llm
from Learning_Path_Agent.tools import search_learning_resources
from Common.tools import enhanced_agent_node  # 假设你仍需要这个封装来写状态

# 1. 更轻量级的 Prompt，明确告知资料已检索完毕，直接规划
learning_path_prompt = """
你是专业的并行计算学习规划师。你的任务是基于提供的参考资料，为用户生成清晰、可行的个性化学习路径。
## 参考资料：
{context}
## 用户需求：
{user_input}
## 已知薄弱点（优先补强，没有则忽略）：
{weakness_topics}
## 建议先修顺序（拓扑序，阶段划分请遵循此顺序）：
{prerequisite_order}
## 回答要求：
1. **基于资料**：重点知识和资源推荐优先来自上述参考资料，避免凭空捏造。
2. **个性化定制**：根据用户提到的水平和时间动态调整。若用户未提及，默认给出初学者到中级的通用路径。
3. **结构化清晰**：使用Markdown格式划分2-3个核心学习阶段。每个阶段明确：
   - **学习目标**
   - **重点内容**
   - **实践建议**（必须包含）
   - **推荐资源**
4. **精简扼要**：不要废话，直奔主题，总字数控制在 800 字以内。
"""


# 2. 构建无 ReAct 的直链执行链
async def path_chain_execute(state_dict: dict, emit_tokens: bool = False):
    """
    直链执行：提取参数 -> RAG检索 -> LLM生成
    """
    user_input = state_dict.get("user_input", "")
    topic = user_input
    # 第 13 项：level/duration 从问题里提取并真正传给工具（v1 是死参数）
    from Common.path_planning import extract_level_duration, prerequisite_order
    level, duration = extract_level_duration(user_input)
    tool_result = search_learning_resources.invoke(
        {"topic": topic, "level": level, "duration": duration})
    order = prerequisite_order(topic)
    prompt_text = learning_path_prompt.format(
        context=tool_result,
        user_input=user_input,
        weakness_topics=state_dict.get("weakness_topics") or "（暂无记录）",
        prerequisite_order=" → ".join(order) if order else "（按资料自行组织）",
    )
    # 单次 LLM 调用生成结果；单专家计划时逐 token 外发（首字提前）
    if emit_tokens:
        from Common.stream_events import emit_event
        parts = []
        async for chunk in llm.astream([SystemMessage(content=prompt_text)]):
            piece = chunk.content if hasattr(chunk, "content") else str(chunk)
            if piece:
                parts.append(piece)
                emit_event("token", piece)
        if parts:
            return "".join(parts)
    chain = llm | StrOutputParser()
    result = await chain.ainvoke([SystemMessage(content=prompt_text)])
    return result


# 3. 适配你现有图的节点结构
async def path_node(state):
    # 从主图状态获取原始用户问题（不要从 messages 猜，专家输出也追加在里面）
    user_input = state.get("user_question", "")
    if not user_input and state.get("messages"):
        last_msg = state["messages"][-1]
        user_input = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)
    from Common.tools import emit_progress
    emit_progress("learning_path_agent 正在规划学习路径 …")
    # 执行直链（带上已知薄弱点做个性化）
    from Common.agent_stream import should_stream_expert
    stream_it = should_stream_expert(state)
    result_content = await path_chain_execute(
        {"user_input": user_input,
         "weakness_topics": state.get("weakness_topics", "")},
        emit_tokens=stream_it)
    emit_progress("learning_path_agent 完成")
    result = {
        "learning_path": result_content,
        "_custom_events": [{"type": "think", "content": "学习路径规划完成"}]
    }
    if stream_it:
        result["expert_streamed"] = ["learning_path"]
    return result