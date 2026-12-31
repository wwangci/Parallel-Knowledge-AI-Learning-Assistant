from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph
import string
import typing
from langgraph.config import get_stream_writer
#from requests_ratelimiter import LimiterSession

# TODO: rate limiter seems failed as it still generate TOO MANY REQUESTS
# BUG: Yfinance建议不要使用session限速
#rate_limit_session = LimiterSession(per_second=0.3)
field_name="concept_explanation"
field_name="quiz_generation"


def emit_progress(content: string):
    """向事件总线发节点进度（与 main.emit 同通道，图外调用打日志）。"""
    from Common.stream_events import emit_event
    emit_event("progress", content)


def generate_custom_stream(type: typing.Literal["think", "normal"], content: string):
    # content = "\n"+content+"\n"
    custom_stream_writer = get_stream_writer()
    return custom_stream_writer({type: content})


def draw_graph(graph: StateGraph, pic_path: string = "output_graph.png"):
    """
    Args:
        graph:Langgraph Compiled State Graph 编译好的langgraph图
    """
    try:
        path = graph.get_graph().draw_mermaid_png()
        with open(pic_path, "wb") as f:
            f.write(path)
    except Exception:
        # This requires some extra dependencies and is optional
        pass


def agent_node(state, agent, name):
    result = agent.invoke(state)
    return {
        "messages": [AIMessage(content=result["messages"][-1].content, name=name)]
    }


async def enhanced_agent_node(state, agent, name, field_name, updated_prompt: str = None, prompt_format_args: dict = None):
    """增强型代理节点：专家流式生成，单专家计划时 token 直达 SSE。

    多专家时不外发草稿 token（final 合成后流式，避免重复）；
    流式失败自动回退整段调用。expert_streamed 标记已外发字段，
    final 单专家透传据此跳过分片重发。
    """
    from Common.agent_stream import run_agent_streaming, should_stream_expert
    emit_progress(f"{name} 正在检索与分析 …")
    try:
        if updated_prompt and prompt_format_args:
            format_dict = {
                key: state.get(value, "")
                for key, value in prompt_format_args.items()
            }
            formatted_prompt = updated_prompt.format(**format_dict)
            messages = {'messages': [SystemMessage(content=formatted_prompt)]}
        elif updated_prompt:
            messages = {'messages': [SystemMessage(content=updated_prompt)] + state.get('messages', [])}
        else:
            messages = {'messages': state.get('messages', [])}

        content, streamed = await run_agent_streaming(
            agent, messages, emit_tokens=should_stream_expert(state))
    except Exception as e:
        import traceback
        traceback.print_exc()
        content = f"执行 {name} 时出错：{str(e)}"
        return {
            "messages": [AIMessage(content=content, name=name)],
            field_name: content,
            "next_step": "",
            "_custom_events": [{"type": "normal", "content": content}]
        }

    emit_progress(f"{name} 完成")
    result = {
        "messages": [AIMessage(content=content, name=name)],
        field_name: content,
        "next_step": "",
        "_custom_events": [{"type": "normal", "content": content}]
    }
    if streamed:
        result["expert_streamed"] = [field_name]
    return result
