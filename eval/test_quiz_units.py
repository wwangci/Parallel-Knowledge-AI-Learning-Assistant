# -*- coding: utf-8 -*-
"""薄弱点二/三期桩测试：测验触发/判分/强信号、遗忘衰减、待复习、
答题拦截不误伤、章节热力、图谱节点选择。假 LLM + 临时 sqlite。"""
import json
import os
import random
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "original", "Learning_Assistant"))
from Common.concepts import CONCEPT_BY_ID, chapters
from Common import mastery as M
from Common import quiz as Q

passed = 0


def ok(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"  ok {name}")


class FakeLLM:
    """按 prompt 内容返回固定 JSON：出题/简答判分。"""
    def invoke(self, prompt):
        class R:
            pass
        r = R()
        if "出 1 道四选一" in prompt:
            r.content = json.dumps({
                "question": "Amdahl 定律中串行比例 f=0.1 时最大加速比是？",
                "options": ["A. 5", "B. 10", "C. 20", "D. 无限"],
                "answer": "B", "explanation": "上限 1/f=10"}, ensure_ascii=False)
        elif "出 1 道简答题" in prompt:
            r.content = json.dumps({
                "question": "简述加速比的定义。",
                "options": None, "answer": "串行执行时间与并行执行时间之比",
                "explanation": "S=T1/Tp"}, ensure_ascii=False)
        elif "判断学生简答" in prompt:
            r.content = json.dumps({"correct": "串行" in prompt.split("学生答案:")[1],
                                    "comment": "要点齐全"}, ensure_ascii=False)
        else:
            r.content = "{}"
        return r


# ---- 触发识别 ----
ok("出题触发", Q.is_quiz_trigger("给我出题") and Q.is_quiz_trigger("考考我"))
ok("摸底触发", Q.is_diagnostic_trigger("来一次摸底") and Q.is_quiz_trigger("摸底"))
ok("普通提问非触发", not Q.is_quiz_trigger("什么是加速比"))

# ---- 衰减纯函数 ----
now = datetime(2026, 12, 29, 12, 0, 0)
ok("衰减: 当天不变", M.decayed_mastery(0.8, now, now) == 0.8)
ok("衰减: 14天半衰向基线", abs(M.decayed_mastery(0.8, now - timedelta(days=14), now) - 0.55) < 1e-6)
ok("衰减: 不到0", M.decayed_mastery(0.9, now - timedelta(days=365), now) >= 0.3)
ok("衰减: 薄弱向基线微升有界", 0.1 < M.decayed_mastery(0.1, now - timedelta(days=14), now) < 0.3)
ok("衰减: 无last_seen不衰减", M.decayed_mastery(0.8, None, now) == 0.8)
ok("待复习判定", M.needs_review({"mastery": 0.6, "last_seen": (now - timedelta(days=30)).isoformat()}, now))
ok("未达标不算待复习", not M.needs_review({"mastery": 0.3, "last_seen": (now - timedelta(days=30)).isoformat()}, now))
ok("近期不待复习", not M.needs_review({"mastery": 0.6, "last_seen": now.isoformat()}, now))

# ---- 强信号纯函数 ----
ok("答对突破封顶", M.quiz_update_value(0.75, True) == 0.98 or M.quiz_update_value(0.6, True) == 0.85)
ok("答错扣分下限", M.quiz_update_value(0.2, False) == 0.05)
ok("摸底首答对", M.quiz_update_value(None, True) == 0.55)
ok("摸底首答错", M.quiz_update_value(None, False) == 0.05)

# ---- 临时库全流程 ----
tmp = tempfile.mkdtemp()
db = os.path.join(tmp, "t.db")
conn = sqlite3.connect(db)
conn.execute("CREATE TABLE conversations (id INTEGER PRIMARY KEY, user_id TEXT, "
             "question TEXT, answer TEXT, route TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)")
conn.commit(); conn.close()
llm = FakeLLM()

# 摸底选题覆盖各章
ids, mode = Q.select_quiz_concepts(db, "u1", n=10, diagnostic=True, rng=random.Random(1))
ok("摸底模式", mode == "diagnostic" and len(ids) == 10)
ok("摸底覆盖多章", len({CONCEPT_BY_ID[i]["chapter"] for i in ids}) >= 5)

# 出题 -> 答题 -> 强信号落盘
reply = Q.start_quiz(db, "u1", llm, diagnostic=True, rng=random.Random(2))
ok("摸底出题呈现", "摸底测验" in reply and "题目" in reply)
pending = Q.fetch_pending(db, "u1")
ok("未答题存在", pending is not None and pending["pending_count"] >= 1)

# 答题拦截不误伤
ok("选项字母像答题", Q.looks_like_answer("B", pending))
ok("正常提问不拦截", not Q.looks_like_answer("什么是加速比？", pending))
ok("疑问句不拦截", not Q.looks_like_answer("为什么并行效率低？", pending))
ok("出题词不拦截为答题", not Q.looks_like_answer("再出题", pending))
ok("无未答题不拦截", not Q.looks_like_answer("B", None))

first_concept = pending["concept_id"]
if pending.get("options"):
    ans = pending["answer"]  # 答对
    reply = Q.answer_pending(db, "u1", ans, llm, now=now)
    ok("答对反馈", "答对" in reply)
    m = M.fetch_mastery(db, "u1")[first_concept]["mastery"]
    ok("答对强信号落盘 0.55", abs(m - 0.55) < 1e-6)

# 答错一道选择题
pending = Q.fetch_pending(db, "u1")
while pending and not pending.get("options"):
    Q.answer_pending(db, "u1", "串行时间与并行时间之比", llm, now=now)
    pending = Q.fetch_pending(db, "u1")
if pending:
    wrong = next(x for x in "ABCD" if x != pending["answer"])
    reply = Q.answer_pending(db, "u1", wrong, llm, now=now)
    ok("答错反馈含正确答案", "答错" in reply and pending["answer"] in reply)

# 简答判分
short_q = {"concept_id": "speedup", "question": "简述加速比定义", "options": None,
           "answer": "串行执行时间与并行执行时间之比", "explanation": ""}
correct, _ = Q.grade_short_answer("串行时间除以并行时间", short_q, llm)
ok("简答判分答对", correct)
correct, _ = Q.grade_short_answer("不知道", short_q, llm)
ok("简答判分答错", not correct)
ok("选择题内容文本判分", Q.grade_choice(
    "10", {"options": ["A. 5", "B. 10", "C. 20", "D. 无限"], "answer": "B"}) is True)

# 薄弱优先选题
M.record_question(db, "u2", "什么是Amdahl定律", llm=None, now=now)
ids, mode = Q.select_quiz_concepts(db, "u2", n=3)
ok("薄弱优先模式", mode == "weak" and ids[0] == "amdahl-law")

# 报告：待复习 + 章节热力
conn = sqlite3.connect(db)
M.ensure_mastery_table(conn)
old = (now - timedelta(days=40)).isoformat(sep=" ")
conn.execute("INSERT OR REPLACE INTO concept_mastery VALUES (?,?,?,?,?,?,?,?,?)",
             ("u3", "speedup", 0.7, 3, 2, old, "quiz:correct", old, old))
conn.execute("INSERT OR REPLACE INTO concept_mastery VALUES (?,?,?,?,?,?,?,?,?)",
             ("u3", "amdahl-law", 0.3, 1, 1, now.isoformat(sep=" "), "ask:definition", old, old))
conn.commit(); conn.close()
report = M.build_report(db, "u3", now=now)
ok("报告含待复习段", "待复习" in report and "加速比" in report)
ok("报告含章节概览", "章节概览" in report and "并行计算性能评测" in report)
ok("章节热力行数=章数", len(M.chapter_heat_lines(M.fetch_mastery(db, "u3"), now)) == len(chapters()))

# 图谱节点选择：已探索+先修，限量，灰先修
picked = M.select_graph_concepts(M.fetch_mastery(db, "u3"), limit=40, now=now)
picked_ids = [cid for cid, _ in picked]
ok("图谱含已探索", "amdahl-law" in picked_ids and "speedup" in picked_ids)
ok("图谱含先修灰节点", any(m is None for _cid, m in picked) or
   all(CONCEPT_BY_ID[c]["prerequisites"] == [] or
       all(p in picked_ids for p in CONCEPT_BY_ID[c]["prerequisites"])
       for c in picked_ids))
ok("图谱限量", len(M.select_graph_concepts(
    {c["id"]: {"mastery": 0.3, "last_seen": now.isoformat()}
     for c in __import__("Common.concepts", fromlist=["CONCEPTS"]).CONCEPTS},
    limit=40, now=now)) <= 40)

print(f"\n全部 {passed} 项桩测试通过")
