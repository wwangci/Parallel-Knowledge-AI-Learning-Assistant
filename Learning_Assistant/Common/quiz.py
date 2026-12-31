# -*- coding: utf-8 -*-
"""
测验闭环（薄弱点二期）：出题 -> 答题判分 -> 掌握度强信号更新。

设计（复试讲解口径）：
- 提问只是弱信号（封顶 0.75），测验是强信号：答对 +0.25 可突破封顶
  进入绿色已掌握，答错 -0.30。没有测验证据就不判"学会了"。
- 出题优先针对薄弱概念；无薄弱数据时摸底模式按章抽概念，
  答完灰色（未探索）变红/绿，解决冷启动。
- 题目逐道呈现：一次生成一批存 quiz_sessions，用户答完一道推下一道。
- 答题拦截保守：只有存在未答题且消息像答题（选项字母/短答）才拦截，
  正常提问（疑问句、触发词）一律放行走正常图，宁可漏拦不可误伤。
"""
import json
import random
import re
import sqlite3
from datetime import datetime

try:
    from Common.concepts import CONCEPTS, CONCEPT_BY_ID, chapters
    from Common import mastery as mastery_mod
except ImportError:  # 独立运行/测试时
    from concepts import CONCEPTS, CONCEPT_BY_ID, chapters
    import mastery as mastery_mod

QUIZ_TRIGGER_PATTERNS = [
    r"出题", r"测验", r"考考我", r"考我", r"练习题", r"来道题", r"做题",
    r"摸底", r"测试一下我", r"quiz",
]
DIAGNOSTIC_PATTERNS = [r"摸底", r"测测我的水平", r"水平测试"]

# 明显是正常提问的开头/句式，答题拦截时放行
_QUESTION_HINTS = re.compile(
    r"[？?]\s*$|^(什么是|什么叫|如何|怎么|为什么|解释|介绍|生成|给我|帮我|请问|"
    r"区别|对比|学习路径|薄弱点|知识图谱|掌握度)")
_CHOICE_RE = re.compile(r"^\s*(?:我选|选|答案是|答案)?\s*([A-Da-d])\s*[.、)）]?\s*$")


def is_quiz_trigger(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in QUIZ_TRIGGER_PATTERNS)


def is_diagnostic_trigger(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in DIAGNOSTIC_PATTERNS)


def looks_like_answer(text: str, pending: dict) -> bool:
    """保守判定消息是否为对未答题目的作答。"""
    if not pending:
        return False
    t = (text or "").strip()
    if not t or len(t) > 300:
        return False
    if is_quiz_trigger(t):
        return False
    if pending.get("options") and _CHOICE_RE.match(t):
        return True
    if _QUESTION_HINTS.search(t):
        return False
    # 简答题：短文本且不像提问，视为作答；选择题也允许答选项内容文本
    return len(t) <= 200


# ============================================================
# 存储
# ============================================================
def ensure_quiz_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS quiz_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            question TEXT NOT NULL,
            options TEXT,
            answer TEXT NOT NULL,
            explanation TEXT,
            mode TEXT DEFAULT 'weak',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            answered_at DATETIME,
            user_answer TEXT,
            correct INTEGER
        )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_quiz_user_pending "
                 "ON quiz_sessions(user_id, answered_at, id)")


def _connect(db_path):
    conn = sqlite3.connect(db_path)
    ensure_quiz_table(conn)
    mastery_mod.ensure_mastery_table(conn)
    return conn


def fetch_pending(db_path: str, user_id: str):
    """最早一道未答题（逐道呈现），无则 None。"""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, concept_id, question, options, answer, explanation, mode "
            "FROM quiz_sessions WHERE user_id=? AND answered_at IS NULL "
            "ORDER BY id LIMIT 1", (user_id,)).fetchone()
        pending_count = conn.execute(
            "SELECT COUNT(*) FROM quiz_sessions WHERE user_id=? "
            "AND answered_at IS NULL", (user_id,)).fetchone()[0]
    finally:
        conn.close()
    if not row:
        return None
    return {"id": row[0], "concept_id": row[1], "question": row[2],
            "options": json.loads(row[3]) if row[3] else None,
            "answer": row[4], "explanation": row[5] or "", "mode": row[6],
            "pending_count": pending_count}


def save_questions(db_path: str, user_id: str, questions: list, mode: str):
    conn = _connect(db_path)
    try:
        for q in questions:
            conn.execute(
                "INSERT INTO quiz_sessions (user_id, concept_id, question, "
                "options, answer, explanation, mode) VALUES (?,?,?,?,?,?,?)",
                (user_id, q["concept_id"], q["question"],
                 json.dumps(q["options"], ensure_ascii=False) if q.get("options") else None,
                 q["answer"], q.get("explanation", ""), mode))
        conn.commit()
    finally:
        conn.close()


# ============================================================
# 选题与出题
# ============================================================
def select_quiz_concepts(db_path: str, user_id: str, n: int = 3,
                         diagnostic: bool = False, rng=None):
    """
    返回 (concept_ids, mode)。
    - diagnostic 或无账本：摸底，按章轮抽概念覆盖各章；
    - 有薄弱：薄弱优先（衰减后掌握度升序），不足补待关注/已探索随机；
    - 无薄弱但有账本：已探索中掌握度低的优先（复习测验）。
    """
    rng = rng or random.Random()
    mastery_map = mastery_mod.fetch_mastery(db_path, user_id)
    if diagnostic or not mastery_map:
        by_chapter = {}
        for c in CONCEPTS:
            by_chapter.setdefault(c["chapter"], []).append(c["id"])
        picked, pools = [], {ch: list(ids) for ch, ids in by_chapter.items()}
        for ids in pools.values():
            rng.shuffle(ids)
        chs = chapters()
        i = 0
        while len(picked) < n and any(pools.values()):
            pool = pools[chs[i % len(chs)]]
            if pool:
                picked.append(pool.pop())
            i += 1
        return picked, "diagnostic"
    scored = sorted(
        ((mastery_mod.decayed_mastery(info["mastery"], info.get("last_seen")), cid)
         for cid, info in mastery_map.items()))
    weak = [cid for m, cid in scored if m < mastery_mod.WEAK_THRESHOLD]
    rest = [cid for m, cid in scored if m >= mastery_mod.WEAK_THRESHOLD]
    rng.shuffle(rest)
    picked = (weak + rest)[:n]
    return picked, ("weak" if weak else "review")


def _parse_generated(text: str, concept_id: str):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        raise ValueError("no json")
    data = json.loads(m.group(0))
    question = str(data["question"]).strip()
    answer = str(data["answer"]).strip()
    if not question or not answer:
        raise ValueError("empty question/answer")
    options = data.get("options")
    if options:
        options = [str(o).strip() for o in options if str(o).strip()][:4]
        if len(options) < 2:
            options = None
        elif answer.upper() not in ("A", "B", "C", "D")[:len(options)]:
            # 答案给了选项文本时映射回字母
            for i, opt in enumerate(options):
                if answer in opt or opt in answer:
                    answer = "ABCD"[i]
                    break
            else:
                options = None  # 答案对不上选项，降级简答
        else:
            answer = answer.upper()
    return {"concept_id": concept_id, "question": question, "options": options,
            "answer": answer, "explanation": str(data.get("explanation", "")).strip()}


def generate_question(concept_id: str, llm, kind: str = "choice") -> dict:
    """LLM 出一道题；失败时抛错由调用方跳过该概念（不编造题目）。"""
    c = CONCEPT_BY_ID[concept_id]
    if kind == "choice":
        fmt = ('{"question": "题干", "options": ["A. ...", "B. ...", "C. ...", "D. ..."], '
               '"answer": "B", "explanation": "一句话解析"}')
        kind_text = "四选一选择题，干扰项要似是而非"
    else:
        fmt = '{"question": "题干", "options": null, "answer": "标准答案要点", "explanation": "一句话解析"}'
        kind_text = "简答题，答案要点不超过 50 字"
    prompt = (
        f"你是并行计算课程教师。针对概念「{c['name']}」（{c['chapter']}）出 1 道{kind_text}，"
        "考查理解而非死记硬背，难度适中。\n"
        f"严格输出 JSON，不要其他文字: {fmt}")
    resp = llm.invoke(prompt)
    text = resp.content if hasattr(resp, "content") else str(resp)
    return _parse_generated(text, concept_id)


def start_quiz(db_path: str, user_id: str, llm, n: int = 3,
               diagnostic: bool = False, rng=None) -> str:
    """生成一批题存表并呈现第一道；已有未答题时先继续旧题。"""
    pending = fetch_pending(db_path, user_id)
    if pending:
        return ("你还有未答完的题目，先答完这道：\n\n" + format_question(pending))
    concept_ids, mode = select_quiz_concepts(
        db_path, user_id, n=10 if diagnostic else n,
        diagnostic=diagnostic, rng=rng)
    questions, errors = [], 0
    for i, cid in enumerate(concept_ids):
        try:
            # 选择题为主，每 3 道插 1 道简答，判分路径都覆盖
            questions.append(generate_question(
                cid, llm, kind="short" if i % 3 == 2 else "choice"))
        except Exception as e:
            errors += 1
            print(f"[Quiz] 出题失败 {cid}: {e}")
    if not questions:
        return "出题失败了（模型输出无法解析），稍后再试一次。"
    save_questions(db_path, user_id, questions, mode)
    first = fetch_pending(db_path, user_id)
    head = {"diagnostic": "摸底测验开始，共 %d 题，覆盖各章概念，答完能看出你的红绿分布。",
            "weak": "针对你的薄弱概念出 %d 道题，答对掌握度 +0.25，答错 −0.30。",
            "review": "复习测验共 %d 题，确认已学概念是否还记得。"}[mode] % len(questions)
    return head + "\n\n" + format_question(first)


def format_question(q: dict) -> str:
    c = CONCEPT_BY_ID.get(q["concept_id"], {"name": q["concept_id"]})
    lines = [f"**题目**（概念：{c['name']}，还剩 {q.get('pending_count', 1)} 题）",
             q["question"]]
    if q.get("options"):
        lines += q["options"]
        lines.append("直接回复选项字母即可（如 B）。")
    else:
        lines.append("直接回复你的答案即可。")
    return "\n".join(lines)


# ============================================================
# 判分
# ============================================================
def grade_choice(user_text: str, pending: dict):
    """返回 True/False；无法识别选项返回 None。"""
    m = _CHOICE_RE.match((user_text or "").strip())
    if m:
        return m.group(1).upper() == str(pending["answer"]).strip().upper()
    # 答了选项内容文本：与正确选项做包含匹配
    options = pending.get("options") or []
    ans_idx = "ABCD".find(str(pending["answer"]).strip().upper())
    if 0 <= ans_idx < len(options):
        correct_text = re.sub(r"^[A-D][.、)）]\s*", "", options[ans_idx])
        t = (user_text or "").strip()
        if t and (t in correct_text or correct_text in t):
            return True
        if any(t and t in re.sub(r"^[A-D][.、)）]\s*", "", o) for o in options):
            return False
    return None


def grade_short_answer(user_text: str, pending: dict, llm):
    """LLM 判分，返回 (correct, comment)；失败降级关键词重叠判定。"""
    prompt = (
        "你是并行计算课程教师，判断学生简答是否基本正确（抓住要点即可，不要求逐字）。\n"
        f"题目: {pending['question']}\n标准答案: {pending['answer']}\n"
        f"学生答案: {user_text}\n"
        '严格输出 JSON: {"correct": true/false, "comment": "一句话点评"}')
    try:
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group(0))
        return bool(data["correct"]), str(data.get("comment", "")).strip()
    except Exception as e:
        print(f"[Quiz] 简答判分降级关键词判定: {e}")
        keys = [k for k in re.split(r"[，。；、\s]+", pending["answer"]) if len(k) >= 2]
        hit = sum(1 for k in keys if k in (user_text or ""))
        return (hit >= max(1, len(keys) // 2)), "（自动判分降级，仅供参考）"


def answer_pending(db_path: str, user_id: str, user_text: str, llm,
                   now: datetime = None) -> str:
    """判分 + 更新掌握度强信号 + 呈现下一题/总结。调用前先 looks_like_answer。"""
    now = now or datetime.now()
    pending = fetch_pending(db_path, user_id)
    if not pending:
        return "当前没有未答的题目。说“出题”开始测验，或“摸底”做一次水平摸底。"
    if pending.get("options"):
        correct = grade_choice(user_text, pending)
        comment = ""
        if correct is None:
            return "没看懂你的选项，直接回复 A/B/C/D 字母即可。\n\n" + format_question(pending)
    else:
        correct, comment = grade_short_answer(user_text, pending, llm)

    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE quiz_sessions SET answered_at=?, user_answer=?, correct=? WHERE id=?",
            (now.isoformat(sep=" "), user_text, 1 if correct else 0, pending["id"]))
        conn.commit()
    finally:
        conn.close()

    new_mastery = mastery_mod.apply_quiz_result(
        db_path, user_id, pending["concept_id"], correct, now=now)
    c = CONCEPT_BY_ID.get(pending["concept_id"], {"name": pending["concept_id"]})
    state_cn = {"weak": "🔴薄弱", "watch": "🟡待关注",
                "mastered": "🟢已掌握"}[mastery_mod.state_of(new_mastery)]
    lines = [
        ("✅ 答对了！" if correct else "❌ 答错了。")
        + (f"正确答案：{pending['answer']}。" if pending.get("options") and not correct else ""),
    ]
    if pending.get("explanation"):
        lines.append(f"解析：{pending['explanation']}")
    if comment:
        lines.append(comment)
    lines.append(f"概念「{c['name']}」掌握度更新为 {new_mastery:.2f}（{state_cn}）"
                 + ("，已突破提问封顶进入已掌握。" if new_mastery > 0.75 else "。"))

    nxt = fetch_pending(db_path, user_id)
    if nxt:
        lines.append("\n下一题：\n" + format_question(nxt))
    else:
        conn = _connect(db_path)
        try:
            total, right = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(correct),0) FROM quiz_sessions "
                "WHERE user_id=? AND answered_at IS NOT NULL", (user_id,)).fetchone()
        finally:
            conn.close()
        lines.append(f"\n本轮测验答完。累计答题 {total} 道，答对 {right} 道。"
                     "说“我的薄弱点”看更新后的报告，或“出题”再来一轮。")
    return "\n".join(lines)
