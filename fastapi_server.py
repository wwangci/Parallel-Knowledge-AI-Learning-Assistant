import json
import sys
import os
import sqlite3
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from datetime import datetime

# ---------- 路径配置（基于本文件位置，换目录/换机不用改） ----------
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
LEARNING_ASSISTANT_DIR = PROJECT_ROOT / "Learning_Assistant"
for _p in (str(PROJECT_ROOT), str(LEARNING_ASSISTANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# ---------- 数据库路径 ----------
DB_PATH = str(LEARNING_ASSISTANT_DIR / "db" / "conversations.db")
# ---------- 导入多智能体图 ----------
try:
    from Learning_Assistant.main import graph, AgentState

    GRAPH_AVAILABLE = True
except ImportError as e:
    print(f"导入图失败: {e}")
    GRAPH_AVAILABLE = False
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from Common.llm import llm
from Common.session_memory import build_context, extract_user_id, split_history
from Clustering_Agent.analyzer import extract_answer_summary, clean_text, is_valid_question, analyze_user
from Common import mastery as mastery_mod
from Common import quiz as quiz_mod
from Experiment_Agent import is_experiment_trigger, run_experiment
import threading


# ---------- 辅助函数：查询用户薄弱点 ----------
_backfill_started = set()

def get_user_weakness_from_db(user_id: str) -> str:
    """概念掌握度报告（一期）；旧聚类主题作附录保留作冷启动兜底。"""
    if not os.path.exists(DB_PATH):
        return "薄弱点分析功能尚未初始化（数据库文件不存在）。"
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        # 旧聚类附录
        appendix = ""
        try:
            rows = cursor.execute(
                "SELECT topic, advice FROM user_weakness WHERE user_id = ? "
                "ORDER BY generated_at DESC LIMIT 5", (user_id,)).fetchall()
            if rows:
                appendix = "**附录：历史提问主题聚类（旧版）**\n" + "\n".join(
                    f"- {t}：{a}" for t, a in rows)
        except sqlite3.Error:
            pass
        recent = [r[0] for r in cursor.execute(
            "SELECT question FROM conversations WHERE user_id = ? "
            "ORDER BY timestamp DESC LIMIT 5", (user_id,)).fetchall()]
        history_count = cursor.execute(
            "SELECT COUNT(*) FROM conversations WHERE user_id = ?",
            (user_id,)).fetchone()[0]
        conn.close()

        mastery_map = mastery_mod.fetch_mastery(DB_PATH, user_id)
        note = ""
        if not mastery_map and history_count > 0 and user_id not in _backfill_started:
            # 历史回填：后台批量标注最近 50 条提问建账本，本次先给提示
            _backfill_started.add(user_id)
            def _bf():
                try:
                    n = mastery_mod.backfill_from_history(DB_PATH, user_id, llm=llm)
                    print(f"[Mastery] 历史回填完成 {user_id}: {n} 条")
                except Exception as e:
                    print(f"[Mastery] 历史回填失败: {e}")
            threading.Thread(target=_bf, daemon=True).start()
            note = "\n\n（正在根据你的历史提问生成概念画像，稍后再问一次“我的薄弱点”查看完整报告。）"
        return mastery_mod.build_report(
            DB_PATH, user_id, recent_questions=list(reversed(recent)),
            cluster_appendix=appendix) + note
    except Exception as e:
        print(f"[ERROR] 查询薄弱点失败: {e}")
        return "查询薄弱点时发生内部错误，请稍后再试。"


def get_weakness_topics(user_id: str) -> str:
    """学习路径注入：优先返回薄弱概念名，兼容旧签名（查不到返回空串）。"""
    if not os.path.exists(DB_PATH):
        return ""
    try:
        mastery_map = mastery_mod.fetch_mastery(DB_PATH, user_id)
        weak = sorted(
            (info["mastery"], cid) for cid, info in mastery_map.items()
            if info["mastery"] < mastery_mod.WEAK_THRESHOLD)
        if weak:
            from Common.concepts import CONCEPT_BY_ID
            return "、".join(CONCEPT_BY_ID[cid]["name"] for _m, cid in weak[:5]
                             if cid in CONCEPT_BY_ID)
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT topic FROM user_weakness WHERE user_id = ? "
            "ORDER BY generated_at DESC LIMIT 5", (user_id,)).fetchall()
        conn.close()
        return "、".join(r[0] for r in rows if r[0])
    except Exception:
        return ""


# ---------- FastAPI 应用 ----------
app = FastAPI(title="Parallel AI Learning Assistant API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
from fastapi.staticfiles import StaticFiles
import os

# 获取 generated_graphs 目录的绝对路径
# 假设你的启动文件在项目根目录，而 generated_graphs 在根目录下
GRAPH_DIR = os.path.join(os.path.dirname(__file__), "generated_graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)
# 挂载静态文件路由，这样前端访问 /graphs/xxx.png 就能拿到图片
app.mount("/graphs", StaticFiles(directory=GRAPH_DIR), name="graphs")


# ---------- 核心修复：将写入DB的同步操作抽离，放入后台线程 ----------
def save_conversation_sync(user_message: str, content: str, user_id: str = "default_user"):
    try:
        clean_user_msg = clean_text(user_message)
        clean_content = clean_text(content)
        if is_valid_question(clean_user_msg):
            brief_answer = extract_answer_summary(clean_user_msg, clean_content, llm)
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversations (user_id, question, answer, route) VALUES (?, ?, ?, ?)",
                (user_id, clean_user_msg, brief_answer, "auto")
            )
            conn.commit()
            conn.close()
            print(f"[INFO] 对话已记录: {clean_user_msg[:30]}...")
            try:
                tagged = mastery_mod.record_question(
                    DB_PATH, user_id, clean_user_msg, llm=llm)
                if tagged:
                    print(f"[Mastery] 概念标注 {tagged}")
            except Exception as e:
                print(f"[Mastery] 掌握度更新失败（不影响回答）: {e}")
            maybe_auto_cluster(user_id)
        else:
            print(f"[INFO] 拦截非用户问题入库: {user_message[:30]}...")
    except Exception as e:
        print(f"[ERROR] 写入对话失败: {e}")


_cluster_lock = threading.Lock()

def maybe_auto_cluster(user_id: str, threshold: int = 5):
    """新问题攒够 threshold 条就后台重跑聚类，薄弱点报告不再依赖手动脚本。"""
    if not _cluster_lock.acquire(blocking=False):
        return
    def _run():
        try:
            conn = sqlite3.connect(DB_PATH)
            n = conn.execute(
                "SELECT COUNT(*) FROM conversations WHERE user_id = ? AND timestamp > "
                "COALESCE((SELECT MAX(generated_at) FROM user_weakness WHERE user_id = ?),"
                " '1970-01-01')", (user_id, user_id)).fetchone()[0]
            conn.close()
            if n >= threshold:
                print(f"[INFO] 新问题 {n} 条，自动触发薄弱点聚类: {user_id}")
                analyze_user(user_id, llm)
        except Exception as e:
            print(f"[ERROR] 自动聚类失败: {e}")
        finally:
            _cluster_lock.release()
    threading.Thread(target=_run, daemon=True).start()

# ---------- 核心流式生成（多智能体图 + 心跳保活 + 切片模拟流式） ----------
async def generate_stream(user_message: str, user_id: str = "default_user",
                          history: list = None) -> StreamingResponse:
    async def event_stream():
        yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": None}]}) + "\n\n"
        if not GRAPH_AVAILABLE:
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": "后端图加载失败，请检查日志。"}, "finish_reason": "stop"}]
            }) + "\n\n"
            yield "data: [DONE]\n\n"
            return
        # 会话隔离与滚动摘要：历史只来自本请求，旧轮次压摘要、近轮次保原文
        summary, recent = build_context(history or [])
        history_messages = []
        if summary:
            history_messages.append(SystemMessage(
                content=f"以下是本会话更早对话的摘要，供参考：\n{summary}"))
        for role, content in recent:
            history_messages.append(
                HumanMessage(content=content) if role == "user"
                else AIMessage(content=content))
        initial_state = {
            "messages": history_messages + [HumanMessage(content=user_message)],
            "user_question": user_message,
            "user_id": user_id,
            "weakness_topics": get_weakness_topics(user_id),
            "verify_rounds": 0,
            "corrective_context": "",
            "evidence_note": "",
            "_rewritten_query": "",
            "concept": "",
            "learning_path": "",
            "qa": "",
            "knowledge_graph": "",
            "final_answer": [],
            "agent_plan": [],
            "expert_streamed": [],
            "next_step": ""
        }
        # 使用队列解耦图的执行和流的发送，解决长耗时检索导致前端超时断开的问题
        queue = asyncio.Queue()

        async def run_graph():
            # 注册流式事件总线：节点 emit 的 progress/token 直达本队列，
            # 不依赖 langgraph custom writer（用户环境实测静默失效）
            from Common.stream_events import set_sink, reset_sink
            sink_token = set_sink(asyncio.get_running_loop(), queue)
            try:
                # updates=节点状态更新，custom=节点内 emit 的 token/progress 事件
                async for mode, event in graph.astream(
                        initial_state, stream_mode=["updates", "custom"],
                        config={"configurable": {}}):
                    event = (mode, event)
                    await queue.put(event)
            except Exception as e:
                import traceback
                traceback.print_exc()
                await queue.put({"error": str(e)})
            finally:
                reset_sink(sink_token)
                await queue.put(None)  # 图执行结束的信号

        # 在后台启动图执行
        streamed = []  # 已直通的 token，防 final_answer 重复输出
        asyncio.create_task(run_graph())
        try:
            while True:
                try:
                    # 设置5秒超时等待，如果图在5秒内没算完，就发个心跳包保活连接
                    event = await asyncio.wait_for(queue.get(), timeout=5.0)
                except asyncio.TimeoutError:
                    # 发送 SSE 注释作为心跳包，Open WebUI 会忽略它，但能保持连接不断
                    yield ": keep-alive\n\n"
                    continue
                if event is None:
                    break  # 图执行完毕
                if isinstance(event, dict) and "error" in event:
                    error_msg = f"图执行出错：{event['error']}"
                    yield "data: " + json.dumps({
                        "choices": [{"delta": {"content": error_msg}, "finish_reason": "stop"}]
                    }) + "\n\n"
                    yield "data: [DONE]\n\n"
                    break
                mode, payload = event
                if mode == "custom" and isinstance(payload, dict):
                    # 真流式 token 直通。progress 默认不发前端（用户反馈
                    # 进度行像思考过程外泄），只打后端日志；调试时设
                    # SHOW_PROGRESS=1 可恢复引用行显示。
                    if payload.get("type") == "token" and payload.get("content"):
                        streamed.append(payload["content"])
                        msg = {"choices": [{"delta": {"content": payload["content"]},
                                            "finish_reason": None}]}
                        yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    elif payload.get("type") == "progress" and payload.get("content"):
                        print(f"[Progress] {payload['content']}", flush=True)
                        if os.getenv("SHOW_PROGRESS", "0") == "1":
                            msg = {"choices": [{"delta": {
                                "content": f"\n> {payload['content']}\n\n"},
                                "finish_reason": None}]}
                            yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    continue
                # updates：只认 final_answer（final_agent 与闲聊分支都写它）
                for node_name, node_update in payload.items():
                    if node_name in ("final_agent", "normal_router_agent") \
                            and isinstance(node_update, dict) \
                            and node_update.get("final_answer"):
                        final_answer = node_update["final_answer"][0]
                        content = final_answer.content if hasattr(final_answer, 'content') else str(final_answer)
                        asyncio.create_task(asyncio.to_thread(
                            save_conversation_sync, user_message, content, user_id))
                        if not streamed:
                            # 没有 token 事件时的兜底（整段一次发出）
                            msg = {"choices": [{"delta": {"content": content},
                                                "finish_reason": None}]}
                            yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                        msg = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                        yield f"data: {json.dumps(msg)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
            yield "data: [DONE]\n\n"
        except Exception as e:
            import traceback
            traceback.print_exc()
            error_msg = f"流输出错误：{str(e)}"
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": error_msg}, "finish_reason": "stop"}]
            }) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
    )


async def generate_text_stream(report: str):
    async def event_stream():
        yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": None}]}) + "\n\n"
        yield "data: " + json.dumps({"choices": [{"delta": {"content": report}, "finish_reason": "stop"}]}) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
    )



def mastery_graph_reply(user_id: str) -> str:
    """掌握度着色图谱（三期）：已探索概念+先修，节点按三态着色。"""
    if not os.path.exists(DB_PATH):
        return "还没有掌握度数据。先问几个问题，或说“摸底”做一次测验。"
    mastery_map = mastery_mod.fetch_mastery(DB_PATH, user_id)
    if not mastery_map:
        return ("还没有掌握度数据（全部概念未探索）。先问几个并行计算的问题，"
                "或说“摸底”做一次摸底测验，再来看图谱。")
    picked = mastery_mod.select_graph_concepts(mastery_map, limit=40)
    try:
        from Knowledge_Graph_Agent.tools import render_mastery_graph
        rel_url = render_mastery_graph(picked)
    except Exception as e:
        print(f"[MasteryGraph] 渲染失败: {e}")
        return f"掌握度图谱渲染失败：{e}。请确认已安装 graphviz。"
    base = os.getenv("GRAPH_PUBLIC_BASE", "http://localhost:8000").rstrip("/")
    weak = [cid for cid, m in picked if m is not None and m < mastery_mod.WEAK_THRESHOLD]
    from Common.concepts import CONCEPT_BY_ID
    weak_names = "、".join(CONCEPT_BY_ID[c]["name"] for c in weak[:5] if c in CONCEPT_BY_ID)
    text = (f"**你的掌握度图谱**（已探索 {len(mastery_map)} 个概念，图中 {len(picked)} 个节点含先修）\n\n"
            f"![掌握度图谱]({base}{rel_url})\n\n"
            "🔴薄弱 🟡待关注 🟢已掌握 ⚪未探索（先修）。")
    if weak_names:
        text += f"\n当前最薄弱：{weak_names}。说“出题”针对它们测验补强。"
    return text


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    history, user_message = split_history(messages)
    if not user_message and messages:
        last = messages[-1]
        user_message = last.get("content", "") if isinstance(last, dict) else ""
    user_id = extract_user_id(body)  # 写入与读取统一来源
    # 交互式知识图谱（第20项）：返回可拖拽/搜索的网页版图谱链接
    if any(kw in user_message for kw in ["交互图谱", "交互式图谱", "交互式知识图谱"]):
        base = os.getenv("GRAPH_PUBLIC_BASE", "http://localhost:8000").rstrip("/")
        reply = (f"这是你的交互式知识图谱（91 个概念全上图）：{base}/graph/interactive?user_id={user_id}\n\n"
                 "可拖拽、缩放，点击节点看章节/先修/掌握度，顶部可搜索定位。"
                 "🔴薄弱 🟡待关注 🟢已掌握 ⚪未探索。页面需联网加载图表库。")
        return await generate_text_stream(reply)
    # 并行程序实验 Agent（第19项）：保守触发，Docker 沙箱编译运行测加速比
    if is_experiment_trigger(user_message):
        reply = await asyncio.to_thread(
            run_experiment, user_message, llm, db_path=DB_PATH, user_id=user_id)
        return await generate_text_stream(reply)
    # 掌握度图谱（三期）
    if any(kw in user_message for kw in ["掌握度图谱", "我的知识图谱", "掌握图谱"]):
        reply = await asyncio.to_thread(mastery_graph_reply, user_id)
        return await generate_text_stream(reply)
    weakness_keywords = ["薄弱点", "学习建议", "我的薄弱点", "薄弱点分析", "学习报告", "薄弱点报告"]
    if any(kw in user_message for kw in weakness_keywords):
        report = get_user_weakness_from_db(user_id)
        return await generate_text_stream(report)
    # 测验出题（二期）：摸底 10 题 / 薄弱针对 3 题
    if quiz_mod.is_quiz_trigger(user_message):
        reply = await asyncio.to_thread(
            quiz_mod.start_quiz, DB_PATH, user_id, llm,
            diagnostic=quiz_mod.is_diagnostic_trigger(user_message))
        return await generate_text_stream(reply)
    # 答题拦截：有未答题且消息像答题才拦，正常提问放行
    pending = quiz_mod.fetch_pending(DB_PATH, user_id) if os.path.exists(DB_PATH) else None
    if pending and quiz_mod.looks_like_answer(user_message, pending):
        reply = await asyncio.to_thread(
            quiz_mod.answer_pending, DB_PATH, user_id, user_message, llm)
        return await generate_text_stream(reply)
    return await generate_stream(user_message, user_id=user_id, history=history)



@app.get("/graph/interactive", response_class=HTMLResponse)
def graph_interactive(user_id: str = "default_user"):
    """交互式知识图谱（第20项）：91 概念力导向图，节点按掌握度三态着色，
    可拖拽/缩放/点击看先修与掌握度/搜索高亮。页面需联网加载 ECharts CDN。"""
    from Common.interactive_graph import interactive_graph_html
    return interactive_graph_html(DB_PATH, user_id)

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "parallel-ai",
                "object": "model",
                "created": int(datetime.now().timestamp()),
                "owned_by": "parallel-ai-assistant"
            }
        ]
    }


@app.get("/")
def home():
    return {"status": "ok", "msg": "Parallel AI Learning Assistant API is running."}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)