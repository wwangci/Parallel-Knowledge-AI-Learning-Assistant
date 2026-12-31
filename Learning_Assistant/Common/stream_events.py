# -*- coding: utf-8 -*-
"""流式事件总线：progress/token 事件从图节点直达 FastAPI 的 SSE 队列。

为什么不用 langgraph 的 get_stream_writer 作为唯一通道：
实测用户环境中 custom stream 事件全部丢失（progress 无一到达、
答案整段兜底发出），而 emit 静默吞异常导致无从定位。不同
langgraph 版本对 custom writer 的支持与上下文传播不一致，
故自建 contextvar 总线：FastAPI 在 run_graph 任务里注册
(loop, queue)，节点 emit 时直接投递到同一队列；无 sink 时
（图外调用/单元测试）回退 get_stream_writer，再失败则打日志。
"""
import contextvars
import re

_sink = contextvars.ContextVar("stream_event_sink", default=None)


def set_sink(loop, queue):
    """注册当前请求上下文的事件 sink，返回 token 供 reset。"""
    return _sink.set((loop, queue))


def reset_sink(token):
    _sink.reset(token)


def emit_event(event_type: str, content: str) -> bool:
    """投递事件。成功返回 True；无通道返回 False 并打日志（不静默）。"""
    payload = {"type": event_type, "content": content}
    sink = _sink.get()
    if sink is not None:
        loop, queue = sink
        try:
            loop.call_soon_threadsafe(queue.put_nowait, ("custom", payload))
            return True
        except Exception as e:
            print(f"[Stream] sink 投递失败: {type(e).__name__}: {e}")
            return False
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()(payload)
        return True
    except Exception as e:
        print(f"[Stream] 无可用事件通道（{event_type} 事件丢弃）: "
              f"{type(e).__name__}: {e}")
        return False


def split_content(content: str, max_len: int = 48):
    """把整段文本切成小块供分片 emit：优先在句末/换行处断开。

    单专家透传时专家内容已整段生成，分片只是让前端渐进渲染，
    不改变总时长；拼接后与原文逐字一致。
    """
    if not content:
        return []
    pieces, buf = [], ""
    for part in re.split(r"(?<=[。！？；\n])", content):
        if not part:
            continue
        while len(part) > max_len:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(part[:max_len])
            part = part[max_len:]
        if len(buf) + len(part) > max_len and buf:
            pieces.append(buf)
            buf = part
        else:
            buf += part
    if buf:
        pieces.append(buf)
    return pieces
