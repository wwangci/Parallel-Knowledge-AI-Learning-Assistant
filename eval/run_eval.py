# -*- coding: utf-8 -*-
"""
评测 harness（第 17 项地基）：同一评测集，逐组基线开关跑指标。

模式：
  retrieval  调 rag_search，测 Hit@5 / MRR（需 gold_chunk_ids 已标注）
  routing    调 route_node，测 expected_route 命中率（需 LLM API）
  latency    POST 本地 /v1/chat/completions SSE，测首字/总时长（需后端在跑）

基线组别（环境变量开关，启动进程前设置；本脚本只记录不切换，
因为 HYBRID_SEARCH/EMBED_MODEL_NAME 在 Rag_Node import 时读取）：
  A 纯 LLM（不检索）        —— retrieval 模式不适用，看生成层抽查
  B dense only              HYBRID_SEARCH=0 且 --no-rerank
  C dense + rerank          HYBRID_SEARCH=0
  D 混合 + RRF + rerank     HYBRID_SEARCH=1（默认）
  E D + bge-m3              EMBED_MODEL_NAME=BAAI/bge-m3（需先重建索引）
  F E + corrective 循环     全图跑 latency/生成层看证据不足题

用法（在 Bennett 的 Ubuntu 环境、项目根目录）：
  python eval/run_eval.py --mode retrieval --baseline D
  HYBRID_SEARCH=0 python eval/run_eval.py --mode retrieval --baseline C
  python eval/run_eval.py --mode routing --baseline F
  python eval/run_eval.py --mode latency --baseline F --limit 10

结果追加写入 eval/results.jsonl（一行一次运行，含配置快照与指标）。
本批只搭地基并用桩数据验证指标计算，真实基线待标注 gold 后再跑。
"""
import argparse
import hashlib
import json
import os
import sys
import time

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "original", "Learning_Assistant"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Learning_Assistant"))

BASELINES = {
    "A": {"desc": "纯 LLM 不检索", "env": {}},
    "B": {"desc": "dense only", "env": {"HYBRID_SEARCH": "0"}, "no_rerank": True},
    "C": {"desc": "dense + rerank", "env": {"HYBRID_SEARCH": "0"}},
    "D": {"desc": "dense+BM25 混合 + RRF + rerank", "env": {"HYBRID_SEARCH": "1"}},
    "E": {"desc": "D + bge-m3（英文 reranker）", "env": {"HYBRID_SEARCH": "1",
                                        "EMBED_MODEL_NAME": "BAAI/bge-m3",
                                        "RERANKER_MODEL_NAME": "BAAI/bge-reranker-v2-m3"}},
    "F": {"desc": "E + corrective 循环（全图）", "env": {"HYBRID_SEARCH": "1"}},
    "G": {"desc": "E + bge-reranker-v2-m3 中文精排",
          "env": {"HYBRID_SEARCH": "1", "EMBED_MODEL_NAME": "BAAI/bge-m3",
                  "RERANKER_MODEL_NAME": "BAAI/bge-reranker-v2-m3"}},
}

ROUTE_MAP = {"concept": "concept_agent", "qa": "qa_agent",
             "learning_path": "learning_path_agent",
             "knowledge_graph": "knowledge_graph_agent"}


# ============================================================
# 纯指标函数（桩测试覆盖）
# ============================================================
def chunk_id_of(doc) -> str:
    """chunk 无原生 id，用内容哈希做稳定 id（标注与评测共用同一函数）。"""
    content = getattr(doc, "page_content", "") or ""
    meta = getattr(doc, "metadata", {}) or {}
    seed = f"{meta.get('source','')}|{meta.get('page','')}|{content[:500]}"
    return hashlib.md5(seed.encode("utf-8")).hexdigest()[:12]


def hit_at_k(ranked_ids: list, gold_ids: list, k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    return 1.0 if set(ranked_ids[:k]) & set(gold_ids) else 0.0


def reciprocal_rank(ranked_ids: list, gold_ids: list) -> float:
    gold = set(gold_ids)
    for i, cid in enumerate(ranked_ids, 1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def routing_correct(plan: list, expected_route: str) -> bool:
    return ROUTE_MAP.get(expected_route, expected_route) in (plan or [])


def percentile(values: list, p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))
    return s[idx]


def summarize_retrieval(per_question: list) -> dict:
    """per_question: [{hit5, rr}]，只统计有 gold 的题（调用方已过滤）。"""
    n = len(per_question)
    if n == 0:
        return {"n": 0, "hit_at_5": None, "mrr": None}
    return {"n": n,
            "hit_at_5": round(sum(q["hit5"] for q in per_question) / n, 4),
            "mrr": round(sum(q["rr"] for q in per_question) / n, 4)}


def load_questions(path: str, limit: int = None) -> list:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows[:limit] if limit else rows


# ============================================================
# 三种模式（真实运行在用户 Ubuntu 环境；此处只定义不自动执行）
# ============================================================
def run_retrieval(questions: list, baseline: str, top_k: int = 5) -> dict:
    from Rag_Agent.Rag_Node import rag_search
    use_rerank = not BASELINES[baseline].get("no_rerank")
    per_q, skipped = [], 0
    for q in questions:
        if not q.get("gold_chunk_ids"):
            skipped += 1
            continue
        docs = rag_search(q["question"], top_k=top_k, use_reranker=use_rerank)
        ranked = [chunk_id_of(d) for d in docs]
        per_q.append({"id": q["id"], "hit5": hit_at_k(ranked, q["gold_chunk_ids"], 5),
                      "rr": reciprocal_rank(ranked, q["gold_chunk_ids"]),
                      # pooling 补标用：记录实际检索到的 chunk id 与预览
                      "retrieved": ranked,
                      "retrieved_preview": [
                          (d.page_content or "").replace("\n", " ")[:120]
                          for d in docs]})
    result = summarize_retrieval(per_q)
    result.update({"skipped_no_gold": skipped, "per_question": per_q})
    return result


def run_routing(questions: list) -> dict:
    import asyncio
    from main import route_node
    from langchain_core.messages import HumanMessage

    async def _one(q):
        state = {"user_question": q["question"],
                 "messages": [HumanMessage(content=q["question"])]}
        out = await route_node(state)
        return out.get("agent_plan", [])

    per_q = []
    for q in questions:
        plan = asyncio.run(_one(q))
        per_q.append({"id": q["id"], "plan": plan,
                      "correct": routing_correct(plan, q["expected_route"])})
    n = len(per_q)
    return {"n": n, "routing_accuracy": round(
        sum(1 for x in per_q if x["correct"]) / n, 4) if n else None,
        "per_question": per_q}


def run_latency(questions: list, base_url: str = "http://127.0.0.1:8000") -> dict:
    """SSE 首字/总时长。注意：每题真实调用 API，消耗余额，--limit 控制题量。"""
    import urllib.request
    ttfts, totals, per_q = [], [], []
    for q in questions:
        body = json.dumps({"model": "parallel-ai", "stream": True, "messages": [
            {"role": "user", "content": q["question"]}]}).encode()
        req = urllib.request.Request(
            base_url + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        start = time.time()
        ttft = None
        first_event = None
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    delta = json.loads(line[5:])["choices"][0]["delta"]
                except Exception:
                    continue
                content = delta.get("content") or ""
                if content and first_event is None:
                    first_event = time.time() - start
                # TTFT 只计正文首字：progress 引用行（> ⏳）不算正文
                if content and ttft is None and "⏳" not in content:
                    ttft = time.time() - start
        total = time.time() - start
        ttfts.append(ttft or total)
        totals.append(total)
        per_q.append({"id": q["id"], "ttft_s": round(ttft or total, 2),
                      "first_event_s": round(first_event or total, 2),
                      "total_s": round(total, 2)})
    return {"n": len(per_q),
            "ttft_p50_s": round(percentile(ttfts, 50), 2),
            "ttft_p95_s": round(percentile(ttfts, 95), 2),
            "total_p50_s": round(percentile(totals, 50), 2),
            "total_p95_s": round(percentile(totals, 95), 2),
            "per_question": per_q}


def main():
    ap = argparse.ArgumentParser(description="评测 harness（第 17 项）")
    ap.add_argument("--mode", choices=["retrieval", "routing", "latency"], required=True)
    ap.add_argument("--baseline", choices=list(BASELINES), default="D")
    ap.add_argument("--questions", default=os.path.join(EVAL_DIR, "eval_questions_draft.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    cfg = BASELINES[args.baseline]
    mismatched = {k: (os.environ.get(k), v) for k, v in cfg["env"].items()
                  if os.environ.get(k) not in (None, v)}
    if mismatched:
        print(f"警告: 环境变量与基线 {args.baseline} 不一致 {mismatched}，"
              "Rag_Node 在 import 时读开关，请带正确环境变量重启脚本。")
    questions = load_questions(args.questions, args.limit)
    print(f"模式={args.mode} 基线={args.baseline}（{cfg['desc']}）题量={len(questions)}")
    if args.mode == "retrieval":
        result = run_retrieval(questions, args.baseline)
        if result["n"] == 0:
            print("没有已标注 gold_chunk_ids 的题，先跑 label_gold.py 标注。")
    elif args.mode == "routing":
        result = run_routing(questions)
    else:
        result = run_latency(questions, args.base_url)
    record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode,
              "baseline": args.baseline, "env": {k: os.environ.get(k) for k in
              ("HYBRID_SEARCH", "EMBED_MODEL_NAME", "RERANKER_MODEL_NAME")},
              "metrics": {k: v for k, v in result.items() if k != "per_question"},
              "per_question": result.get("per_question", [])}
    out = os.path.join(EVAL_DIR, "results.jsonl")
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record["metrics"], ensure_ascii=False, indent=2))
    print(f"已追加到 {out}")


if __name__ == "__main__":
    main()
