# -*- coding: utf-8 -*-
"""手动历史回填：用 conversations 历史提问批量建概念掌握度账本。
用法: python backfill_mastery.py [user_id]（默认全部用户，最近 50 条/人）"""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Common import mastery as mastery_mod
from database import DB_PATH

if __name__ == "__main__":
    from Common.llm import llm
    if len(sys.argv) > 1:
        users = [sys.argv[1]]
    else:
        conn = sqlite3.connect(DB_PATH)
        users = [r[0] for r in conn.execute(
            "SELECT DISTINCT user_id FROM conversations").fetchall()]
        conn.close()
    for uid in users:
        n = mastery_mod.backfill_from_history(DB_PATH, uid, llm=llm)
        print(f"{uid}: 回填 {n} 条")
    print("回填完成")
