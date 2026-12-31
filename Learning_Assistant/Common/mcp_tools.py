# -*- coding: utf-8 -*-
"""
MCP Server 纯逻辑层（第 18 项）。

设计原则：
- 本模块只做格式化/查询，不依赖 MCP SDK，可脱离 SDK 单测；
  mcp_server.py 只是把这里的三个函数注册成 MCP tool。
- 三个工具全部只读：教材检索只读向量库、概念查询只读预置表、
  薄弱摘要以 sqlite mode=ro 打开账本（不建文件、不建表、不写库）。
  因此这里不用 mastery.fetch_mastery —— 它会 ensure_mastery_table
  （CREATE TABLE IF NOT EXISTS），对只读边界而言是写操作。
- import 本模块不加载任何模型：rag_search 在首次真正检索时才懒加载，
  且加载前默认关掉 Rag_Node 的 import 期预热（RAG_PRELOAD=0），
  模型由 rag_search 内部的 get_*() 按需加载。
- 返回结构化 dict（JSON 可序列化），MCP 客户端的 LLM 可直接读字段，
  其中 search 额外带 formatted_text 方便整段引用。
"""
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

try:
    from Common.concepts import CONCEPTS, CONCEPT_BY_ID, TOTAL_CONCEPTS
    from Common.citations import citation_label
    from Common.mastery import decayed_mastery, state_of
except ImportError:  # 在 Common 目录内独立运行/测试时
    from concepts import CONCEPTS, CONCEPT_BY_ID, TOTAL_CONCEPTS
    from citations import citation_label
    from mastery import decayed_mastery, state_of

# Learning_Assistant/db/conversations.db（与 fastapi_server.py 的 DB_PATH 一致，
# 基于本文件位置推导，换目录/换机不用改）
DEFAULT_DB_PATH = str(Path(__file__).resolve().parent.parent / "db" / "conversations.db")

TOP_K_MIN, TOP_K_MAX, TOP_K_DEFAULT = 1, 10, 5
# 单片段内容上限：防止异常长 chunk 把 MCP 响应撑爆；正常 chunk 远小于此
MAX_CONTENT_CHARS = 4000


def clamp_top_k(top_k) -> int:
    """top_k 限幅到 [1, 10]；非数字/None 回退默认值。"""
    if isinstance(top_k, bool) or top_k is None:
        return TOP_K_DEFAULT
    try:
        value = int(top_k)
    except (TypeError, ValueError):
        return TOP_K_DEFAULT
    return max(TOP_K_MIN, min(TOP_K_MAX, value))


def _default_search_fn():
    """懒加载真实 rag_search。import 期不触发模型加载；
    关掉 Rag_Node 的预热，模型在 rag_search 首次调用时按需加载。"""
    os.environ.setdefault("RAG_PRELOAD", "0")
    from Rag_Agent.Rag_Node import rag_search
    return rag_search


def _doc_parts(doc):
    """兼容 Document 对象与 dict 两种片段表示，返回 (content, metadata)。"""
    if isinstance(doc, dict):
        content = doc.get("page_content") or doc.get("content") or ""
        metadata = doc.get("metadata") or {}
    else:
        content = getattr(doc, "page_content", "") or ""
        metadata = getattr(doc, "metadata", None) or {}
    if not isinstance(metadata, dict):
        metadata = {}
    # 只保留标量元数据，保证结果 JSON 可序列化（source/chapter/page 等）
    metadata = {k: v for k, v in metadata.items()
                if isinstance(v, (str, int, float, bool)) or v is None}
    return str(content).strip(), metadata


def search_textbook_tool(query, top_k=TOP_K_DEFAULT, search_fn=None) -> dict:
    """
    教材检索：返回带引用头（章节/页码/来源）的结构化片段列表。

    search_fn 可注入（桩测试用假函数）；默认懒加载 Rag_Agent.rag_search。
    检索异常不向上抛，收敛为结构化 error，MCP 客户端可据此向用户说明。
    """
    q = (query or "").strip() if isinstance(query, str) else ""
    k = clamp_top_k(top_k)
    base = {"query": q, "top_k": k, "count": 0, "results": []}
    if not q:
        return {**base, "message": "查询不能为空，请输入要检索的教材内容或概念。",
                "formatted_text": "查询不能为空，请输入要检索的教材内容或概念。"}
    try:
        fn = search_fn if search_fn is not None else _default_search_fn()
        docs = fn(q, top_k=k) or []
    except Exception as e:  # 模型/索引未就绪等：给客户端可读的错误而非 traceback
        msg = f"教材检索失败：{e}"
        return {**base, "error": str(e), "message": msg, "formatted_text": msg}

    results = []
    for i, doc in enumerate(list(docs)[:k], start=1):
        content, metadata = _doc_parts(doc)
        truncated = len(content) > MAX_CONTENT_CHARS
        if truncated:
            content = content[:MAX_CONTENT_CHARS] + "..."
        label = citation_label(metadata, i)
        results.append({
            "index": i,
            "citation": label,
            "content": content,
            "metadata": metadata,
            "truncated": truncated,
            "formatted": f"{label}\n{content}",
        })
    if not results:
        msg = (f"未找到与「{q}」相关的教材内容。教材范围为《并行计算导论》，"
               "可换个说法或用概念名重试；若问题本就超出教材，请明确标注为教材外补充。")
        return {**base, "message": msg, "formatted_text": msg}
    return {
        **base,
        "count": len(results),
        "results": results,
        "message": f"找到 {len(results)} 个相关教材片段。",
        "formatted_text": "\n\n".join(r["formatted"] for r in results),
    }


def _concept_brief(concept: dict) -> dict:
    return {"id": concept["id"], "name": concept["name"],
            "chapter": concept["chapter"]}


def _find_concept(query: str):
    """按 id / 中文名 / 别名精确匹配（英文不分大小写），返回概念或 None。"""
    lowered = query.lower()
    if lowered in CONCEPT_BY_ID:
        return CONCEPT_BY_ID[lowered]
    for c in CONCEPTS:
        if c["name"] == query or c["name"].lower() == lowered:
            return c
    for c in CONCEPTS:
        if any(alias.lower() == lowered for alias in c["aliases"]):
            return c
    return None


def _suggestions(query: str, limit: int = 5) -> list:
    """未精确命中时给相近概念（子串包含，任一方向），方便客户端改问。"""
    lowered = query.lower()
    hits = []
    for c in CONCEPTS:
        terms = [c["id"], c["name"]] + c["aliases"]
        if any(lowered in t.lower() or t.lower() in lowered for t in terms if t):
            hits.append(_concept_brief(c))
        if len(hits) >= limit:
            break
    return hits


def get_concept_tool(name) -> dict:
    """
    概念查询：按 id / 中文名 / 别名查预置概念表（91 个概念）。
    返回章节、先修（id+名称+章节）、别名、后续概念（以它为先修者）。
    """
    q = (name or "").strip() if isinstance(name, str) else ""
    if not q:
        return {"found": False, "query": q,
                "message": "概念名不能为空，可传概念 id、中文名或别名。",
                "suggestions": []}
    concept = _find_concept(q)
    if concept is None:
        suggestions = _suggestions(q)
        msg = f"概念表中没有「{q}」。"
        if suggestions:
            msg += "相近概念：" + "、".join(
                f"{s['name']}（{s['id']}）" for s in suggestions) + "。"
        return {"found": False, "query": q, "message": msg,
                "suggestions": suggestions}
    prerequisites = [_concept_brief(CONCEPT_BY_ID[pid])
                     for pid in concept["prerequisites"] if pid in CONCEPT_BY_ID]
    successors = [_concept_brief(c) for c in CONCEPTS
                  if concept["id"] in c["prerequisites"]]
    return {
        "found": True,
        "query": q,
        "id": concept["id"],
        "name": concept["name"],
        "chapter": concept["chapter"],
        "aliases": list(concept["aliases"]),
        "prerequisites": prerequisites,
        "successors": successors,
        "message": (f"{concept['name']}（{concept['id']}）属于「{concept['chapter']}」，"
                    f"先修 {len(prerequisites)} 个，后续概念 {len(successors)} 个。"),
    }


def _read_mastery_rows(db_path: str, user_id: str):
    """
    只读读取账本，返回 (db_exists, {concept_id: info})。
    文件不存在 / 无 concept_mastery 表时返回空账本，绝不创建文件或表：
    sqlite 以 mode=ro 打开，任何写尝试都会被 sqlite 本身拒绝。
    """
    path = Path(db_path)
    if not path.is_file():
        return False, {}
    uri = "file:" + quote(str(path.resolve())) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='concept_mastery'").fetchone()
        if not has_table:
            return True, {}
        rows = conn.execute(
            "SELECT concept_id, mastery, evidence_count, ask_count, "
            "last_seen, last_event FROM concept_mastery WHERE user_id=?",
            (user_id,)).fetchall()
    finally:
        conn.close()
    return True, {r[0]: {"mastery": r[1], "evidence_count": r[2],
                         "ask_count": r[3], "last_seen": r[4],
                         "last_event": r[5]} for r in rows}


def get_weakness_tool(user_id, db_path=None, now: datetime = None) -> dict:
    """
    薄弱摘要（只读）：覆盖率、薄弱 Top5、待关注、已掌握/未探索计数。
    分数均为遗忘衰减后现值（decayed_mastery，读取时计算不写库）；
    三态口径与 mastery.state_of 一致：<0.45 薄弱、<=0.75 待关注、>0.75 已掌握，
    账本无记录 = 未探索（绝不判薄弱）。
    now 仅供测试注入固定时间，正常调用不要传。
    """
    uid = (user_id or "").strip() if isinstance(user_id, str) else ""
    path = str(db_path) if db_path else DEFAULT_DB_PATH
    now = now or datetime.now()
    empty = {
        "user_id": uid, "db_exists": False,
        "total_concepts": TOTAL_CONCEPTS, "explored_count": 0,
        "coverage": 0.0, "coverage_percent": 0.0,
        "unexplored_count": TOTAL_CONCEPTS,
        "weak_count": 0, "watch_count": 0, "mastered_count": 0,
        "weak_top5": [], "watch": [], "mastered": [],
        "average_mastery_explored": None,
    }
    if not uid:
        return {**empty, "message": "user_id 不能为空。"}
    try:
        db_exists, mastery_map = _read_mastery_rows(path, uid)
    except sqlite3.Error as e:
        return {**empty, "error": str(e),
                "message": f"读取掌握度账本失败：{e}"}
    empty["db_exists"] = db_exists
    # 只统计预置概念表内的记录，表外 id（历史脏数据）不计入覆盖率
    mastery_map = {cid: info for cid, info in mastery_map.items()
                   if cid in CONCEPT_BY_ID}
    if not mastery_map:
        msg = ("还没有掌握度数据（全部概念未探索）。先在学习助手里问几个问题"
               "或做一次测验，账本会开始记录；没问过的概念记为未探索，不判薄弱。"
               if db_exists else
               "掌握度账本数据库不存在，全部概念视为未探索。")
        return {**empty, "message": msg}

    weak, watch, mastered = [], [], []
    for cid, info in mastery_map.items():
        shown = decayed_mastery(info["mastery"], info.get("last_seen"), now)
        concept = CONCEPT_BY_ID[cid]
        entry = {
            "id": cid, "name": concept["name"], "chapter": concept["chapter"],
            "mastery": shown, "stored_mastery": info["mastery"],
            "state": state_of(shown),
            "ask_count": info["ask_count"],
            "evidence_count": info["evidence_count"],
            "last_seen": info.get("last_seen"),
        }
        {"weak": weak, "watch": watch, "mastered": mastered}[entry["state"]].append(entry)
    weak.sort(key=lambda e: e["mastery"])
    watch.sort(key=lambda e: e["mastery"])
    mastered.sort(key=lambda e: -e["mastery"])

    explored = len(mastery_map)
    coverage = explored / TOTAL_CONCEPTS
    avg = round(sum(e["mastery"] for e in weak + watch + mastered) / explored, 4)
    return {
        "user_id": uid, "db_exists": True,
        "total_concepts": TOTAL_CONCEPTS, "explored_count": explored,
        "coverage": round(coverage, 4),
        "coverage_percent": round(coverage * 100, 1),
        "unexplored_count": TOTAL_CONCEPTS - explored,
        "weak_count": len(weak), "watch_count": len(watch),
        "mastered_count": len(mastered),
        "weak_top5": weak[:5], "watch": watch[:10], "mastered": mastered[:10],
        "average_mastery_explored": avg,
        "message": (f"已探索 {explored}/{TOTAL_CONCEPTS} 个概念"
                    f"（覆盖率 {coverage * 100:.0f}%）：薄弱 {len(weak)} 个、"
                    f"待关注 {len(watch)} 个、已掌握 {len(mastered)} 个、"
                    f"未探索 {TOTAL_CONCEPTS - explored} 个。"
                    "分数为遗忘衰减后现值。"),
    }
