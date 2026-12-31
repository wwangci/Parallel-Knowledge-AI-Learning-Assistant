import sqlite3
import json
import os
import re

from pathlib import Path
LEARNING_ASSISTANT_DIR = Path(__file__).resolve().parent
DB_PATH = str(LEARNING_ASSISTANT_DIR / "db" / "conversations.db")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'<chat_history>.*?</chat_history>', '', text, flags=re.DOTALL)
    text = re.sub(r'###\s*[^:\s]+:.*?(?=###|$)', '', text, flags=re.DOTALL)
    text = re.sub(r'JSON format:.*', '', text, flags=re.DOTALL)
    text = re.sub(r'\{.*?"follow_ups".*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\n{2,}', '\n', text).strip()
    return text


def is_valid_question(q: str) -> bool:
    if not q:
        return False
    # 只要包含 ### 就视为垃圾数据
    if "###" in q:
        return False
    if "<chat_history>" in q:
        return False
    if "JSON format:" in q:
        return False
    if len(q) > 200:
        return False
    if q.startswith("{") and "follow_ups" in q:
        return False
    return True


def clean_databases():
    if not os.path.exists(DB_PATH):
        print("数据库不存在，跳过清理。")
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    print("正在清理 conversations 表...")
    cursor.execute("SELECT rowid, question, answer FROM conversations")
    rows = cursor.fetchall()
    deleted_conv = 0
    updated_conv = 0
    for rowid, q, a in rows:
        q_clean = clean_text(q)
        a_clean = clean_text(a)
        if not is_valid_question(q_clean):
            cursor.execute("DELETE FROM conversations WHERE rowid = ?", (rowid,))
            deleted_conv += 1
        elif q_clean != q or a_clean != a:
            cursor.execute("UPDATE conversations SET question = ?, answer = ? WHERE rowid = ?",
                           (q_clean, a_clean, rowid))
            updated_conv += 1
    print(f"conversations 表清理完成：删除 {deleted_conv} 条脏数据，更新 {updated_conv} 条数据。")
    print("正在清理 user_weakness 表...")
    cursor.execute("SELECT rowid, questions FROM user_weakness")
    rows = cursor.fetchall()
    deleted_weakness = 0
    updated_weakness = 0
    for rowid, questions_json in rows:
        try:
            sample_list = json.loads(questions_json)
            new_sample_list = []
            for item in sample_list:
                q = clean_text(item.get("q", ""))
                a = clean_text(item.get("a", ""))
                if is_valid_question(q):
                    new_sample_list.append({"q": q, "a": a})
            if not new_sample_list:
                cursor.execute("DELETE FROM user_weakness WHERE rowid = ?", (rowid,))
                deleted_weakness += 1
            else:
                new_questions_json = json.dumps(new_sample_list, ensure_ascii=False)
                if new_questions_json != questions_json:
                    cursor.execute("UPDATE user_weakness SET questions = ? WHERE rowid = ?",
                                   (new_questions_json, rowid))
                    updated_weakness += 1
        except Exception as e:
            print(f"解析 user_weakness rowid={rowid} 时出错: {e}")
    print(f"user_weakness 表清理完成：删除 {deleted_weakness} 条无效记录，更新 {updated_weakness} 条记录。")
    conn.commit()
    conn.close()
    print("数据库清理全部完成！建议接下来重新运行 run_clustering.py 生成干净的聚类结果。")


if __name__ == "__main__":
    clean_databases()