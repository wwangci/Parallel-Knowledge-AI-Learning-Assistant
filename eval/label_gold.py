# -*- coding: utf-8 -*-
"""
gold chunk 标注工具（第 17 项）：逐题检索 top10 候选，人工勾选真正
回答问题的 chunk，写入 eval_questions_draft.jsonl 的 gold_chunk_ids。

在 Bennett 的 Ubuntu 环境、项目根目录运行（需要现有 FAISS 索引）：
  python eval/label_gold.py            # 只标未标注的题
  python eval/label_gold.py --redo     # 全部重标
  python eval/label_gold.py --limit 5  # 先试 5 题

操作：输入候选编号（空格分隔，如 1 3），回车=无合适 chunk（教材外题），
s=跳过，q=保存退出。每题标注完立即落盘，中断不丢进度。
chunk id 与 run_eval.chunk_id_of 同一函数，保证标注/评测口径一致。
"""
import argparse
import json
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(EVAL_DIR), "original", "Learning_Assistant"))
sys.path.insert(0, os.path.join(os.path.dirname(EVAL_DIR), "Learning_Assistant"))

from run_eval import chunk_id_of, load_questions  # noqa: E402

QUESTIONS_PATH = os.path.join(EVAL_DIR, "eval_questions_draft.jsonl")
SKIP_CATEGORIES = {"out_of_scope", "ambiguous"}  # 教材外/模糊题不标 gold


def save_questions(rows: list, path: str = QUESTIONS_PATH):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def parse_selection(text: str, n_candidates: int):
    """返回 ('gold', [idx...]) / ('none', []) / ('skip', None) / ('quit', None)。"""
    t = (text or "").strip().lower()
    if t == "q":
        return "quit", None
    if t == "s":
        return "skip", None
    if t == "":
        return "none", []
    idxs = []
    for part in t.replace(",", " ").split():
        if not part.isdigit() or not (1 <= int(part) <= n_candidates):
            return "invalid", None
        idxs.append(int(part) - 1)
    return "gold", sorted(set(idxs))


def main():
    ap = argparse.ArgumentParser(description="gold chunk 标注")
    ap.add_argument("--redo", action="store_true", help="已标注的也重标")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    from Rag_Agent.Rag_Node import rag_search
    rows = load_questions(QUESTIONS_PATH)
    todo = [r for r in rows
            if r.get("category") not in SKIP_CATEGORIES
            and (args.redo or not r.get("gold_chunk_ids"))]
    if args.limit:
        todo = todo[:args.limit]
    print(f"待标注 {len(todo)} 题（教材外/模糊题自动跳过）")
    done = 0
    for pos, q in enumerate(todo, 1):
        docs = rag_search(q["question"], top_k=args.top_k)
        print(f"\n{'='*60}\n第 {pos}/{len(todo)} 题 {q['id']} [{q['category']}]")
        print(f"问题: {q['question']}")
        print(f"答案应包含关键词: {q.get('gold_keywords')}")
        print("下面是检索到的教材片段，选出真正能回答问题的（★=含关键词，优先看）：")
        for i, d in enumerate(docs, 1):
            meta = getattr(d, "metadata", {}) or {}
            text = (d.page_content or "").replace("\n", " ")
            hits = [k for k in (q.get("gold_keywords") or []) if k and k in text]
            mark = "★" if hits else " "
            preview = text[:110]
            for k in hits:
                preview = preview.replace(k, f"【{k}】")
            print(f"\n{mark}[{i}] 章节={meta.get('chapter')} 页={meta.get('page')}"
                  f"{' 命中:' + ','.join(hits) if hits else ''}")
            print(f"    {preview}...")
        while True:
            sel = input("勾选编号(空格分隔)/回车=无/s=跳过/q=退出: ")
            kind, idxs = parse_selection(sel, len(docs))
            if kind != "invalid":
                break
            print("输入无效，请输入 1-%d 的编号。" % len(docs))
        if kind == "quit":
            break
        if kind == "skip":
            continue
        q["gold_chunk_ids"] = [chunk_id_of(docs[i]) for i in idxs]
        q["gold_pages"] = [getattr(docs[i], "metadata", {}).get("page")
                           for i in idxs]
        q["annotation_status"] = "labeled" if idxs else "no_gold_in_textbook"
        save_questions(rows)
        done += 1
        print(f"已保存 {q['id']}: gold={q['gold_chunk_ids']}")
    labeled = sum(1 for r in rows if r.get("gold_chunk_ids"))
    print(f"\n本次标注 {done} 题，累计已标注 {labeled}/{len(rows)}。"
          "标完后跑: python eval/run_eval.py --mode retrieval --baseline D")


if __name__ == "__main__":
    main()
