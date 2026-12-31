# eval/test_agent_stream_units.py
"""专家流式生成桩测试：token 外发、工具轮不外泄、回退、透传不重复。

运行：python eval/test_agent_stream_units.py
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "original" / "Learning_Assistant"))

from Common.agent_stream import (extract_final_content, extract_stream_token,
                                 run_agent_streaming, should_stream_expert)
from Common.stream_events import reset_sink, set_sink

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"  ok {name}")


def chunk(content="", tool=False):
    return SimpleNamespace(
        content=content,
        tool_call_chunks=[{"name": "retrieve"}] if tool else [],
        tool_calls=[{"name": "retrieve"}] if tool else [])


def stream_event(c):
    return {"event": "on_chat_model_stream", "data": {"chunk": c}}


def end_event(content, tool=False):
    return {"event": "on_chat_model_end",
            "data": {"output": chunk(content, tool=tool)}}


# --- 纯函数 ---
check("普通 token 可外发", extract_stream_token(stream_event(chunk("加速"))) == "加速")
check("工具轮 chunk 不外泄",
      extract_stream_token(stream_event(chunk('{"query":"x"}', tool=True))) == "")
check("非 stream 事件不外发",
      extract_stream_token({"event": "on_tool_start", "data": {}}) == "")
check("最终轮内容可取", extract_final_content(end_event("完整答案")) == "完整答案")
check("工具轮 end 不是最终内容", extract_final_content(end_event("", tool=True)) is None)
check("单专家计划外发", should_stream_expert({"agent_plan": ["final_agent"]}))
check("多专家计划不外发草稿",
      not should_stream_expert({"agent_plan": ["learning_path_agent", "final_agent"]}))
check("无 plan 默认外发", should_stream_expert({}))


class FakeAgent:
    """模拟 ReAct：先工具轮，再最终回答逐 token。"""
    async def astream_events(self, messages, version="v2"):
        yield stream_event(chunk('{"query":"加速比"}', tool=True))
        yield end_event("", tool=True)
        for piece in ["加速比", "是串行", "除以并行。"]:
            yield stream_event(chunk(piece))
        yield end_event("加速比是串行除以并行。")

    async def ainvoke(self, messages):
        return {"messages": [SimpleNamespace(content="整段回退答案")]}


class FailBeforeTokenAgent:
    async def astream_events(self, messages, version="v2"):
        raise RuntimeError("stream not supported")
        yield  # pragma: no cover

    async def ainvoke(self, messages):
        return {"messages": [SimpleNamespace(content="整段回退答案")]}


class FailAfterTokenAgent:
    async def astream_events(self, messages, version="v2"):
        yield stream_event(chunk("已发出的部分"))
        raise RuntimeError("connection dropped")


async def run_with_sink(agent, emit=True):
    queue = asyncio.Queue()
    token = set_sink(asyncio.get_running_loop(), queue)
    try:
        content, streamed = await run_agent_streaming(
            agent, {"messages": []}, emit_tokens=emit)
        await asyncio.sleep(0.05)
    finally:
        reset_sink(token)
    events = []
    while not queue.empty():
        events.append(queue.get_nowait()[1])
    return content, streamed, events


content, streamed, events = asyncio.run(run_with_sink(FakeAgent()))
check("流式内容完整", content == "加速比是串行除以并行。")
check("streamed 标记为真", streamed)
check("token 逐个外发", [e["content"] for e in events] ==
      ["加速比", "是串行", "除以并行。"])
check("工具参数未外泄", all("query" not in e["content"] for e in events))

content, streamed, events = asyncio.run(run_with_sink(FakeAgent(), emit=False))
check("多专家不外发但内容完整",
      content == "加速比是串行除以并行。" and not streamed and events == [])

content, streamed, events = asyncio.run(run_with_sink(FailBeforeTokenAgent()))
check("首 token 前失败回退整段", content == "整段回退答案" and not streamed)

content, streamed, events = asyncio.run(run_with_sink(FailAfterTokenAgent()))
check("已发 token 后失败用已发文本不重跑",
      content == "已发出的部分" and streamed)

print(f"\n全部 {passed} 项桩测试通过")
