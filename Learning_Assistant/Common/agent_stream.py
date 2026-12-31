# -*- coding: utf-8 -*-
"""专家 ReAct agent 流式生成：只外发最终回答 token，工具轮不外泄。

背景：concept/qa 专家原先 agent.invoke 整段生成完才返回，
正文首字中位 33.8s。本模块用 astream_events 逐 token 转发到
stream_events 事件总线，首字提前到检索完成后的生成首 token。

规则：
- 只处理 on_chat_model_stream 事件的文本 content；
  带 tool_call_chunks 的 chunk 是工具调用参数，绝不外发；
- 最终内容取最后一次 on_chat_model_end 的输出（与 invoke 的
  messages[-1] 等价）；拿不到时用已流式文本拼接兜底；
- 流式在发出任何 token 前失败 -> 回退整段 invoke/ainvoke；
  已发出 token 后失败 -> 用已发文本作答，不重跑（防重复输出）；
- 是否外发由调用方决定（单专家计划才外发，多专家由 final
  合成流式，避免草稿与终稿重复出现在用户面前）。
本模块不 import langchain，鸭子类型便于桩测试。
"""
from Common.stream_events import emit_event


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _content_text(content) -> str:
    """把 chunk content 归一为文本；多模态 list 只取 text 段。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


def extract_stream_token(event) -> str:
    """从 astream_events 事件提取可外发 token；不可外发返回 ''。"""
    if not isinstance(event, dict):
        return ""
    if event.get("event") != "on_chat_model_stream":
        return ""
    chunk = (event.get("data") or {}).get("chunk")
    if chunk is None:
        return ""
    # 工具调用轮：chunk 带 tool_call_chunks，参数绝不外发
    if _get(chunk, "tool_call_chunks") or _get(chunk, "tool_calls"):
        return ""
    return _content_text(_get(chunk, "content", ""))


def extract_final_content(event) -> str:
    """从 on_chat_model_end 提取该轮完整输出；非该事件返回 None。"""
    if not isinstance(event, dict):
        return None
    if event.get("event") != "on_chat_model_end":
        return None
    output = (event.get("data") or {}).get("output")
    if output is None:
        return None
    if _get(output, "tool_calls"):
        return None  # 工具调用轮不是最终回答
    return _content_text(_get(output, "content", ""))


def should_stream_expert(state) -> bool:
    """单专家计划才外发专家 token。

    plan_dispatcher 已 pop 当前专家，剩余 plan 只剩 final_agent
    即单专家；多专家时专家产出是草稿，由 final 合成后流式。
    无 agent_plan（图外直调/旧调用）默认外发。
    """
    plan = (state or {}).get("agent_plan")
    if not plan:
        return True
    return list(plan) == ["final_agent"]


def _msg_text(msg) -> str:
    if _get(msg, "tool_calls"):
        return ""
    return _content_text(_get(msg, "content", ""))


def _extract_updates_content(payload):
    """从 astream updates 载荷提取 (最终AI文本, 是否见工具结果)。"""
    final, tool_seen = "", False
    if not isinstance(payload, dict):
        return final, tool_seen
    for node_update in payload.values():
        if not isinstance(node_update, dict):
            continue
        for msg in node_update.get("messages") or []:
            mtype = _get(msg, "type") or type(msg).__name__
            if "Tool" in str(mtype) or _get(msg, "tool_call_id"):
                tool_seen = True
                continue
            text = _msg_text(msg)
            if text:
                final = text
    return final, tool_seen


async def run_agent_streaming(agent, messages, emit_tokens=True):
    """流式运行 agent，返回 (content, streamed_bool)。

    主通道 LangGraph astream(stream_mode=["messages","updates"])：
    messages 逐 token，updates 捕获最终内容与工具执行痕迹。
    关键：即使 relay 不产 token，只要 updates 捕获到最终内容就直接
    返回，绝不整段重跑（旧版 astream_events 无产出时 ainvoke 从头
    再检索一遍，总时长翻倍）。仅当流式在工具执行前失败/无任何
    产出时才回退整段；工具已执行却无最终内容时也不重跑检索，
    返回已流式文本或空并打诊断日志，由上层兜底。
    """
    streamed_parts, final_content = [], ""
    tool_seen = False
    diag = {}
    def note(k):
        diag[k] = diag.get(k, 0) + 1
    try:
        if hasattr(agent, "astream"):
            async for item in agent.astream(
                    messages, stream_mode=["messages", "updates"]):
                if not (isinstance(item, tuple) and len(item) == 2):
                    note("bare_item"); continue
                mode, payload = item
                note(f"mode:{mode}")
                if mode == "messages":
                    chunk = payload[0] if isinstance(payload, tuple) else payload
                    if _get(chunk, "tool_call_chunks") or _get(chunk, "tool_calls"):
                        note("tool_chunk"); continue
                    # 只外发 AI chunk，工具结果消息不外发
                    if _get(chunk, "tool_call_id") or "Tool" in type(chunk).__name__:
                        tool_seen = True; note("tool_msg"); continue
                    token = _content_text(_get(chunk, "content", ""))
                    if token:
                        streamed_parts.append(token)
                        if emit_tokens:
                            emit_event("token", token)
                elif mode == "updates":
                    text, seen = _extract_updates_content(payload)
                    tool_seen = tool_seen or seen
                    if text:
                        final_content = text
        else:
            async for event in agent.astream_events(messages, version="v2"):
                note(str(event.get("event") if isinstance(event, dict) else type(event).__name__))
                token = extract_stream_token(event)
                if token:
                    streamed_parts.append(token)
                    if emit_tokens:
                        emit_event("token", token)
                end_content = extract_final_content(event)
                if end_content:
                    final_content = end_content
                if isinstance(event, dict) and event.get("event") in ("on_tool_end", "on_tool_start"):
                    tool_seen = True
    except Exception as e:
        if streamed_parts and emit_tokens:
            print(f"[AgentStream] 流式中途失败，用已发文本兜底: {type(e).__name__}: {e} diag={diag}")
            return "".join(streamed_parts), True
        if final_content:
            print(f"[AgentStream] 流式异常但已捕获最终内容，不重跑: {type(e).__name__}: {e} diag={diag}")
            return final_content, bool(streamed_parts and emit_tokens)
        if tool_seen:
            print(f"[AgentStream] 工具已执行后流式失败，不重复检索: {type(e).__name__}: {e} diag={diag}")
            return "".join(streamed_parts), bool(streamed_parts and emit_tokens)
        print(f"[AgentStream] 流式失败（工具未执行），回退整段: {type(e).__name__}: {e} diag={diag}")
        return await _run_agent_fallback(agent, messages), False
    content = final_content or "".join(streamed_parts)
    if content:
        if not streamed_parts:
            print(f"[AgentStream] 无 token 流但已捕获最终内容（relay 可能非流式），不重跑 diag={diag}")
        return content, bool(streamed_parts and emit_tokens)
    if tool_seen:
        print(f"[AgentStream] 工具已执行但无最终内容，不重复检索 diag={diag}")
        return "", False
    print(f"[AgentStream] 流式无产出且工具未执行，回退整段 diag={diag}")
    return await _run_agent_fallback(agent, messages), False


async def _run_agent_fallback(agent, messages) -> str:
    """整段调用回退：优先 ainvoke，其次 invoke。"""
    if hasattr(agent, "ainvoke"):
        result = await agent.ainvoke(messages)
    else:
        result = agent.invoke(messages)
    msgs = result.get("messages") if isinstance(result, dict) else None
    if msgs:
        return _content_text(getattr(msgs[-1], "content", ""))
    return ""
