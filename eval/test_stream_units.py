# eval/test_stream_units.py
"""流式事件总线桩测试：progress/token 直达队列、分片拼接一致。

运行：python eval/test_stream_units.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "original" / "Learning_Assistant"))

from Common.stream_events import emit_event, reset_sink, set_sink, split_content

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"  ok {name}")


async def collect():
    queue = asyncio.Queue()
    token = set_sink(asyncio.get_running_loop(), queue)
    try:
        check("emit progress 成功", emit_event("progress", "正在执行 concept_agent …"))
        pieces = split_content("加速比是串行时间除以并行时间。" * 10)
        for piece in pieces:
            emit_event("token", piece)
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.05)
    finally:
        reset_sink(token)
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events, pieces


events, pieces = asyncio.run(collect())
check("progress 先到", events[0] == ("custom", {"type": "progress",
      "content": "正在执行 concept_agent …"}))
tokens = [e[1]["content"] for e in events[1:]]
check("token 分片多于一片", len(tokens) > 1)
check("分片拼接与原文一致",
      "".join(tokens) == "加速比是串行时间除以并行时间。" * 10)
check("分片长度受控", all(len(p) <= 48 for p in pieces))
check("空文本分片为空", split_content("") == [])
check("短文本单片", split_content("你好。") == ["你好。"])
long_no_punct = "并" * 200
check("无标点长文本硬切拼接一致",
      "".join(split_content(long_no_punct)) == long_no_punct)
check("无 sink 时不抛错（回退 writer 并打日志）",
      emit_event("progress", "图外调用") in (True, False))

print(f"\n全部 {passed} 项桩测试通过")
