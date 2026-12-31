# -*- coding: utf-8 -*-
"""
概念掌握度追踪（Knowledge Tracing-lite，一期）。

核心思想（复试讲解口径）：
- 旧方案把"问过什么"聚类当薄弱点，信号错误；本模块维护每用户每概念的
  掌握度账本（concept_mastery 表），提问是弱信号、测验是强信号（二期）。
- 三态：账本中无记录 = 未探索（灰，绝不判薄弱）；mastery<0.45 薄弱（红）；
  0.45-0.75 待关注（黄）；>0.75 已掌握（绿，仅提问信号封顶 0.75，
  绿色必须靠测验确认，防止"问得多=学会了"的误判）。
- 更新规则是可解释的规则化更新而非训练模型：数据量不足以训 DKT，
  规则透明、每条结论可溯源到提问证据。
- 标注两级：关键词/别名匹配零成本先行；匹配不到才调 LLM 结构化标注，
  Pydantic 校验、概念 id 必须在预置表内，失败降级为未标注不阻塞主流程。
"""
import json
import re
import sqlite3
from datetime import datetime, timedelta

try:
    from Common.concepts import CONCEPTS, CONCEPT_BY_ID, TOTAL_CONCEPTS
except ImportError:  # 独立运行/测试时
    from concepts import CONCEPTS, CONCEPT_BY_ID, TOTAL_CONCEPTS

# ---- 掌握度规则常量 ----
INITIAL_MASTERY = 0.30       # 首次提问：不熟但有接触
REPEAT_PENALTY = 0.08        # 7 天内重复问同一概念：没学会
REPEAT_WINDOW_DAYS = 7
ADVANCED_BONUS = 0.10        # 应用/对比类问题：基础已过
ASK_ONLY_CAP = 0.75          # 仅提问信号封顶，绿色需测验
MASTERY_FLOOR = 0.05
WEAK_THRESHOLD = 0.45        # 红
MASTERED_THRESHOLD = 0.75    # 绿（>0.75）
# 二期：测验强信号与遗忘衰减
QUIZ_CORRECT_BONUS = 0.25    # 答对：可突破 ASK_ONLY_CAP 进绿色
QUIZ_WRONG_PENALTY = 0.30    # 答错
QUIZ_CAP = 0.98
DECAY_HALF_LIFE_DAYS = 14    # 遗忘半衰期
DECAY_BASELINE = 0.30        # 向基线衰减而非到 0：学过总留点底子

QUESTION_TYPES = ("definition", "comparison", "troubleshooting", "application", "other")
_ADVANCED_TYPES = ("comparison", "application")


# ============================================================
# 问题类型规则判断
# ============================================================
_TYPE_PATTERNS = [
    ("comparison", r"区别|对比|比较|异同|哪个好|vs\.?| versus |不同之处"),
    ("troubleshooting", r"报错|错误|失败|不工作|为什么.*(慢|卡|错)|debug|异常|死锁了"),
    ("application", r"如何(用|实现|优化|设计)|怎么(用|实现|优化|写)|应用|实例|例子|代码"),
    ("definition", r"什么是|是什么|定义|概念|介绍|解释|原理"),
]


def classify_question_type(question: str) -> str:
    q = (question or "").lower()
    for qtype, pat in _TYPE_PATTERNS:
        if re.search(pat, q):
            return qtype
    return "other"


# ============================================================
# 标注：关键词匹配优先，LLM 兜底
# ============================================================
def match_concepts_by_keyword(question: str, max_concepts: int = 3):
    """别名/名称子串匹配，按命中长度降序（长别名更具体），返回概念 id 列表。"""
    q = (question or "").lower()
    hits = []
    for c in CONCEPTS:
        best = 0
        for term in [c["name"]] + c["aliases"]:
            t = term.lower()
            if t and t in q:
                best = max(best, len(t))
        if best:
            hits.append((best, c["id"]))
    hits.sort(reverse=True)
    return [cid for _, cid in hits[:max_concepts]]


def _parse_llm_annotation(text: str):
    """校验 LLM 标注输出：JSON 对象，concept_ids 必须在预置表内。
    优先 Pydantic 校验，环境缺失时退化为等价手工校验。"""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        raise ValueError("no json in llm output")
    data = json.loads(m.group(0))
    try:
        from pydantic import BaseModel, field_validator

        class Annotation(BaseModel):
            concept_ids: list
            question_type: str = "other"

            @field_validator("concept_ids")
            @classmethod
            def _check_ids(cls, v):
                valid = [x for x in v if x in CONCEPT_BY_ID]
                if not valid:
                    raise ValueError("no valid concept id")
                return valid[:3]

            @field_validator("question_type")
            @classmethod
            def _check_type(cls, v):
                return v if v in QUESTION_TYPES else "other"

        ann = Annotation(**data)
        return ann.concept_ids, ann.question_type
    except ImportError:
        ids = [x for x in data.get("concept_ids", []) if x in CONCEPT_BY_ID][:3]
        if not ids:
            raise ValueError("no valid concept id")
        qtype = data.get("question_type", "other")
        return ids, qtype if qtype in QUESTION_TYPES else "other"


def annotate_question(question: str, llm=None):
    """
    返回 (concept_ids, question_type, source)。
    source: 'keyword' | 'llm' | 'none'。LLM 失败降级 none，不抛错。
    """
    qtype = classify_question_type(question)
    ids = match_concepts_by_keyword(question)
    if ids:
        return ids, qtype, "keyword"
    if llm is None:
        return [], qtype, "none"
    catalog = "\n".join(f"{c['id']}: {c['name']}（{c['chapter']}）" for c in CONCEPTS)
    prompt = (
        "把下面的学生问题标注到概念表中最相关的 1-3 个概念，并判断问题类型。\n"
        "只能使用表中的概念 id，不要发明新概念。\n"
        f"概念表:\n{catalog}\n\n问题: {question}\n\n"
        '严格输出 JSON: {"concept_ids": ["..."], "question_type": '
        '"definition|comparison|troubleshooting|application|other"}'
    )
    try:
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
        ids, llm_type = _parse_llm_annotation(text)
        return ids, (llm_type if qtype == "other" else qtype), "llm"
    except Exception as e:
        print(f"[Mastery] LLM 标注失败，降级未标注: {e}")
        return [], qtype, "none"


# ============================================================
# 掌握度更新规则（纯函数）
# ============================================================
def update_mastery_value(current, ask_count: int, last_seen, question_type: str,
                         now: datetime = None) -> float:
    """
    current=None 表示首次提问。规则：
    - 首次: 0.30（应用/对比类首次提问说明有基础，0.40）
    - 7 天内重复提问: -0.08，下限 0.05（反复问=没学会）
    - 应用/对比类问题: +0.10（能问进阶问题说明基础已过）
    - 仅提问信号封顶 0.75：绿色已掌握必须由测验（二期）确认
    """
    now = now or datetime.now()
    if current is None:
        base = INITIAL_MASTERY + (ADVANCED_BONUS if question_type in _ADVANCED_TYPES else 0.0)
        return round(min(base, ASK_ONLY_CAP), 4)
    value = float(current)
    if last_seen is not None and ask_count >= 1:
        if isinstance(last_seen, str):
            try:
                last_seen = datetime.fromisoformat(last_seen)
            except ValueError:
                last_seen = None
        if last_seen is not None and now - last_seen <= timedelta(days=REPEAT_WINDOW_DAYS):
            value -= REPEAT_PENALTY
    if question_type in _ADVANCED_TYPES:
        value += ADVANCED_BONUS
    return round(max(MASTERY_FLOOR, min(value, ASK_ONLY_CAP)), 4)


def state_of(mastery) -> str:
    """三态+黄：None=unexplored 灰，<0.45 weak 红，<=0.75 watch 黄，>0.75 mastered 绿。"""
    if mastery is None:
        return "unexplored"
    if mastery < WEAK_THRESHOLD:
        return "weak"
    if mastery <= MASTERED_THRESHOLD:
        return "watch"
    return "mastered"


def decayed_mastery(mastery: float, last_seen, now: datetime = None) -> float:
    """
    遗忘衰减（纯函数，读取时计算不写库）：向基线 0.30 指数衰减，
    半衰期 14 天。学过的概念不会衰减到 0，薄弱概念也不会越放越"会"太多
    （向基线回升幅度有限）。last_seen 缺失/解析失败时不衰减。
    """
    now = now or datetime.now()
    if last_seen is None:
        return round(float(mastery), 4)
    if isinstance(last_seen, str):
        try:
            last_seen = datetime.fromisoformat(last_seen)
        except ValueError:
            return round(float(mastery), 4)
    days = max(0.0, (now - last_seen).total_seconds() / 86400)
    factor = 0.5 ** (days / DECAY_HALF_LIFE_DAYS)
    return round(DECAY_BASELINE + (float(mastery) - DECAY_BASELINE) * factor, 4)


def quiz_update_value(current, correct: bool) -> float:
    """测验强信号更新（纯函数）：答对 +0.25 封顶 0.98，答错 -0.30 下限 0.05。
    current=None（摸底首次接触）以 0.30 为起点再应用。"""
    base = INITIAL_MASTERY if current is None else float(current)
    if correct:
        return round(min(base + QUIZ_CORRECT_BONUS, QUIZ_CAP), 4)
    return round(max(base - QUIZ_WRONG_PENALTY, MASTERY_FLOOR), 4)


def needs_review(info: dict, now: datetime = None) -> bool:
    """待复习判定：曾经达到待关注以上（存储值>=0.45），衰减后跌破 0.45。"""
    if info["mastery"] < WEAK_THRESHOLD:
        return False
    return decayed_mastery(info["mastery"], info.get("last_seen"), now) < WEAK_THRESHOLD


# ============================================================
# 存储
# ============================================================
def ensure_mastery_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS concept_mastery (
            user_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            mastery REAL NOT NULL,
            evidence_count INTEGER NOT NULL DEFAULT 0,
            ask_count INTEGER NOT NULL DEFAULT 0,
            last_seen DATETIME,
            last_event TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, concept_id)
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_mastery_user "
                 "ON concept_mastery(user_id, mastery)")


def record_question(db_path: str, user_id: str, question: str, llm=None,
                    now: datetime = None):
    """标注问题并更新账本，返回标注到的概念 id 列表。失败抛给调用方记日志。"""
    now = now or datetime.now()
    ids, qtype, _src = annotate_question(question, llm=llm)
    if not ids:
        return []
    conn = sqlite3.connect(db_path)
    try:
        ensure_mastery_table(conn)
        for cid in ids:
            row = conn.execute(
                "SELECT mastery, ask_count, last_seen FROM concept_mastery "
                "WHERE user_id=? AND concept_id=?", (user_id, cid)).fetchone()
            if row is None:
                value = update_mastery_value(None, 0, None, qtype, now)
                conn.execute(
                    "INSERT INTO concept_mastery (user_id, concept_id, mastery, "
                    "evidence_count, ask_count, last_seen, last_event) "
                    "VALUES (?,?,?,1,1,?,?)",
                    (user_id, cid, value, now.isoformat(sep=" "), f"ask:{qtype}"))
            else:
                value = update_mastery_value(row[0], row[1], row[2], qtype, now)
                conn.execute(
                    "UPDATE concept_mastery SET mastery=?, evidence_count=evidence_count+1, "
                    "ask_count=ask_count+1, last_seen=?, last_event=?, "
                    "updated_at=CURRENT_TIMESTAMP WHERE user_id=? AND concept_id=?",
                    (value, now.isoformat(sep=" "), f"ask:{qtype}", user_id, cid))
        conn.commit()
    finally:
        conn.close()
    return ids


def fetch_mastery(db_path: str, user_id: str):
    """返回 {concept_id: dict}，表不存在时返回 {}。"""
    conn = sqlite3.connect(db_path)
    try:
        ensure_mastery_table(conn)
        rows = conn.execute(
            "SELECT concept_id, mastery, evidence_count, ask_count, last_seen, last_event "
            "FROM concept_mastery WHERE user_id=?", (user_id,)).fetchall()
    finally:
        conn.close()
    return {r[0]: {"mastery": r[1], "evidence_count": r[2], "ask_count": r[3],
                   "last_seen": r[4], "last_event": r[5]} for r in rows}


def apply_quiz_result(db_path: str, user_id: str, concept_id: str,
                      correct: bool, now: datetime = None) -> float:
    """测验判分后落盘：先按衰减后现值更新（衰减在此刻固化），返回新掌握度。"""
    now = now or datetime.now()
    conn = sqlite3.connect(db_path)
    try:
        ensure_mastery_table(conn)
        row = conn.execute(
            "SELECT mastery, last_seen FROM concept_mastery "
            "WHERE user_id=? AND concept_id=?", (user_id, concept_id)).fetchone()
        if row is None:
            value = quiz_update_value(None, correct)
            conn.execute(
                "INSERT INTO concept_mastery (user_id, concept_id, mastery, "
                "evidence_count, ask_count, last_seen, last_event) "
                "VALUES (?,?,?,1,0,?,?)",
                (user_id, concept_id, value, now.isoformat(sep=" "),
                 "quiz:correct" if correct else "quiz:wrong"))
        else:
            current = decayed_mastery(row[0], row[1], now)
            value = quiz_update_value(current, correct)
            conn.execute(
                "UPDATE concept_mastery SET mastery=?, "
                "evidence_count=evidence_count+1, last_seen=?, last_event=?, "
                "updated_at=CURRENT_TIMESTAMP WHERE user_id=? AND concept_id=?",
                (value, now.isoformat(sep=" "),
                 "quiz:correct" if correct else "quiz:wrong", user_id, concept_id))
        conn.commit()
    finally:
        conn.close()
    return value


def backfill_from_history(db_path: str, user_id: str, llm=None, limit: int = 50) -> int:
    """用历史提问批量建账本（按时间正序重放更新规则），返回处理条数。"""
    conn = sqlite3.connect(db_path)
    try:
        ensure_mastery_table(conn)
        rows = conn.execute(
            "SELECT question, timestamp FROM conversations WHERE user_id=? "
            "ORDER BY timestamp DESC LIMIT ?", (user_id, limit)).fetchall()
    finally:
        conn.close()
    count = 0
    for question, ts in reversed(rows):
        when = None
        if ts:
            try:
                when = datetime.fromisoformat(str(ts))
            except ValueError:
                when = None
        try:
            if record_question(db_path, user_id, question, llm=llm, now=when):
                count += 1
        except Exception as e:
            print(f"[Mastery] 回填单条失败: {e}")
    return count


# ============================================================
# 报告
# ============================================================
def _bar(mastery: float, width: int = 10) -> str:
    filled = int(round(mastery * width))
    return "█" * filled + "░" * (width - filled)


def build_report(db_path: str, user_id: str, recent_questions=None,
                 cluster_appendix: str = "", now: datetime = None) -> str:
    now = now or datetime.now()
    mastery_map = fetch_mastery(db_path, user_id)
    explored = len(mastery_map)
    if explored == 0:
        text = ("**您的知识薄弱点分析报告**\n\n"
                f"还没有掌握度数据（概念表共 {TOTAL_CONCEPTS} 个概念，全部未探索）。\n"
                "先问几个并行计算的问题，或做一次摸底测验，系统会开始记录每个概念的掌握度。\n"
                "说明：没问过的概念记为“未探索”，不会被判为薄弱。")
        if recent_questions:
            text += "\n\n**最近提问**\n" + "\n".join(f"- {q}" for q in recent_questions)
        if cluster_appendix:
            text += "\n\n" + cluster_appendix
        return text

    # 报告展示衰减后掌握度（读取时计算，不写库；下次事件更新时固化）
    weak, watch, mastered, review = [], [], [], []
    for cid, info in mastery_map.items():
        shown = decayed_mastery(info["mastery"], info.get("last_seen"), now)
        entry = (shown, cid, info)
        if needs_review(info, now):
            review.append(entry)
        st = state_of(shown)
        (weak if st == "weak" else watch if st == "watch" else mastered).append(entry)
    for lst in (weak, watch, mastered, review):
        lst.sort()

    coverage = explored / TOTAL_CONCEPTS * 100
    avg = sum(decayed_mastery(v["mastery"], v.get("last_seen"), now)
              for v in mastery_map.values()) / explored
    lines = [
        "**您的知识薄弱点分析报告（概念掌握度）**\n",
        f"覆盖率: 已探索 {explored}/{TOTAL_CONCEPTS} 个概念（{coverage:.0f}%）"
        f" | 已探索概念平均掌握度: {avg:.2f}",
        f"🔴 薄弱 {len(weak)} 个 · 🟡 待关注 {len(watch)} 个 · "
        f"🟢 已掌握 {len(mastered)} 个 · ⚪ 未探索 {TOTAL_CONCEPTS - explored} 个\n",
    ]

    def fmt(entry):
        m, cid, info = entry
        c = CONCEPT_BY_ID.get(cid, {"name": cid, "chapter": "未知章节"})
        last = str(info.get("last_seen") or "")[:10]
        return (f"- {c['name']}（{c['chapter']}）{_bar(m)} {m:.2f}"
                f" · 问过 {info['ask_count']} 次 · 最近 {last}")

    if review:
        lines.append("**⏰ 待复习**（曾经掌握、遗忘衰减跌破 0.45，说“出题”复习测验）")
        lines += [fmt(e) for e in review[:5]]
        lines.append("")
    if weak:
        lines.append("**🔴 薄弱概念 Top5**（优先补这些）")
        lines += [fmt(e) for e in weak[:5]]
        # 先修提示：薄弱概念的先修若也薄弱/未探索，先补先修
        hints = []
        for _m, cid, _i in weak[:5]:
            for pre in CONCEPT_BY_ID.get(cid, {}).get("prerequisites", []):
                pre_m = mastery_map.get(pre, {}).get("mastery")
                if pre_m is None or pre_m < WEAK_THRESHOLD:
                    hints.append(f"{CONCEPT_BY_ID[pre]['name']} → {CONCEPT_BY_ID[cid]['name']}")
        if hints:
            lines.append("先修提醒: " + "；".join(dict.fromkeys(hints)))
        lines.append("")
    if watch:
        lines.append("**🟡 待关注**（有基础，测验确认后可转已掌握）")
        lines += [fmt(e) for e in watch[:5]]
        lines.append("")
    if mastered:
        lines.append("**🟢 已掌握**")
        lines += [fmt(e) for e in mastered[:10]]
        lines.append("")
    lines.append(f"⚪ 未探索 {TOTAL_CONCEPTS - explored} 个概念（没问过不等于不会，"
                 "学习路径会按先修顺序推荐）")
    lines.append("\n**章节概览**（覆盖率 / 已探索平均掌握度）")
    lines += chapter_heat_lines(mastery_map, now)
    if recent_questions:
        lines.append("\n**最近提问**")
        lines += [f"- {q}" for q in recent_questions]
    if cluster_appendix:
        lines.append("\n" + cluster_appendix)
    return "\n".join(lines)


def chapter_heat_lines(mastery_map: dict, now: datetime = None) -> list:
    """章节热力文本条形图（三期，零依赖）：每章覆盖率条 + 平均掌握度。"""
    now = now or datetime.now()
    try:
        from Common.concepts import chapters as _chapters
    except ImportError:
        from concepts import chapters as _chapters
    lines = []
    for ch in _chapters():
        ids = [c["id"] for c in CONCEPTS if c["chapter"] == ch]
        seen = [cid for cid in ids if cid in mastery_map]
        cov = len(seen) / len(ids) if ids else 0
        if seen:
            avg = sum(decayed_mastery(mastery_map[cid]["mastery"],
                                      mastery_map[cid].get("last_seen"), now)
                      for cid in seen) / len(seen)
            avg_text = f"掌握度 {avg:.2f}"
        else:
            avg_text = "未探索"
        lines.append(f"{ch} {_bar(cov)} {len(seen)}/{len(ids)} · {avg_text}")
    return lines


def select_graph_concepts(mastery_map: dict, limit: int = 40,
                          now: datetime = None) -> list:
    """
    掌握度图谱节点选择（三期）：已探索概念（薄弱优先）+ 其先修，
    总数控制在 limit 内。返回 [(concept_id, shown_mastery_or_None)]，
    None 表示先修未探索（灰）。
    """
    now = now or datetime.now()
    explored = sorted(
        ((decayed_mastery(info["mastery"], info.get("last_seen"), now), cid)
         for cid, info in mastery_map.items()))
    picked, seen = [], set()
    for shown, cid in explored:
        if len(picked) >= limit:
            break
        if cid not in seen:
            picked.append((cid, shown)); seen.add(cid)
        for pre in CONCEPT_BY_ID.get(cid, {}).get("prerequisites", []):
            if len(picked) >= limit:
                break
            if pre not in seen:
                pre_info = mastery_map.get(pre)
                pre_shown = (decayed_mastery(pre_info["mastery"],
                                             pre_info.get("last_seen"), now)
                             if pre_info else None)
                picked.append((pre, pre_shown)); seen.add(pre)
    return picked
