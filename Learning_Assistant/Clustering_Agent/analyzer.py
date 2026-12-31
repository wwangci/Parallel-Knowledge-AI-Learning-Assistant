# Learning_Assistant/Clustering_Agent/analyzer.py
import sqlite3
import json
import re
from datetime import datetime, timedelta
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
DB_PATH = os.path.join(parent_dir, 'db', 'conversations.db')
# 与 Rag_Node 共用同一环境变量，换 bge-m3 时两边一起换（默认不变）
EMBED_MODEL = os.environ.get('EMBED_MODEL_NAME', 'sentence-transformers/all-mpnet-base-v2')
_model = None


def get_model():
    # 懒加载：fastapi 只 import 本模块的清洗函数，不该被迫加载模型
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def clean_text(text: str) -> str:
    """清洗文本中的系统提示词、对话历史和JSON模板等垃圾数据"""
    if not text:
        return ""
    # 去除 <chat_history>...</chat_history>
    text = re.sub(r'<chat_history>.*?</chat_history>', '', text, flags=re.DOTALL)
    # 去除 ### 后面跟着的任何标题内容，如 ### Chat History:, ### Task: 等
    text = re.sub(r'###\s*[^:\s]+:.*?(?=###|$)', '', text, flags=re.DOTALL)
    text = re.sub(r'JSON format:.*', '', text, flags=re.DOTALL)
    # 去除包含 follow_ups 的 JSON 结构
    text = re.sub(r'\{.*?"follow_ups".*?\}', '', text, flags=re.DOTALL)
    # 清理多余空行和首尾空格
    text = re.sub(r'\n{2,}', '\n', text).strip()
    return text


def is_valid_question(q: str) -> bool:
    """判断是否为真实的用户提问，过滤掉误录入的系统提示"""
    if not q:
        return False
    # 只要包含 ### 就一律视为系统提示词或格式标记，直接过滤
    if "###" in q:
        return False
    if "<chat_history>" in q:
        return False
    if "JSON format:" in q:
        return False
    # 真实用户提问通常不会超过200字，超长的大概率是系统提示词
    if len(q) > 200:
        return False
    if q.startswith("{") and "follow_ups" in q:
        return False
    return True


def extract_answer_summary(question: str, answer: str, llm) -> str:
    """提取摘要，如果原答案无效则调用LLM直接解释问题"""
    is_invalid = not answer or any(kw in answer for kw in ["信息不足", "无法给出", "无法回答", "无答案", "我不知道"])
    # 如果原答案无效，让LLM直接根据问题生成简短解释
    if is_invalid:
        prompt = f"请用一句话简短解释以下概念或问题（不超过30字），直接输出解释：\n{question}"
        response = llm.invoke(prompt)
        summary = response.content.strip() if hasattr(response, 'content') else str(response).strip()
        if len(summary) > 60:
            summary = summary[:60] + "..."
        return summary if summary else "暂无简介"
    # 原答案有效，则提取核心摘要
    prompt = f"请从以下回答中提取最核心的一句话摘要（不超过30字），直接输出摘要，不要加任何前缀或解释：\n{answer}"
    response = llm.invoke(prompt)
    summary = response.content.strip() if hasattr(response, 'content') else str(response).strip()
    # 提取后二次校验，如果摘要仍包含无效词汇，补救生成
    if any(kw in summary for kw in ["信息不足", "无法给出", "无答案"]):
        prompt = f"请用一句话简短解释以下概念或问题（不超过30字），直接输出解释：\n{question}"
        response = llm.invoke(prompt)
        summary = response.content.strip() if hasattr(response, 'content') else str(response).strip()
        if len(summary) > 60:
            summary = summary[:60] + "..."
    return summary if summary else "暂无简介"


def fetch_user_qa_pairs(user_id: str, llm, days=30):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    since = datetime.now() - timedelta(days=days)
    cursor.execute(
        "SELECT question, answer FROM conversations WHERE user_id = ? AND timestamp > ? ORDER BY timestamp",
        (user_id, since)
    )
    rows = cursor.fetchall()
    conn.close()
    seen = set()
    qa_pairs = []
    for q, a in rows:
        q_clean = clean_text(q)
        if not is_valid_question(q_clean):
            continue
        if q_clean not in seen:
            seen.add(q_clean)
            a_clean = clean_text(a)
            # 入库时 answer 已是简要摘要，短摘要直接复用，避免每次聚类
            # 对全部历史逐条重调 LLM（慢、费钱，还会生成跑偏摘要）
            if a_clean and len(a_clean) <= 80:
                brief = a_clean
            else:
                brief = extract_answer_summary(q_clean, a_clean, llm)
            qa_pairs.append((q_clean, brief))
    return qa_pairs


def cluster_questions(questions, min_clusters=2, max_clusters=4):
    n = len(questions)
    if n < min_clusters:
        return None, None, None
    max_clusters = min(max_clusters, n // 2)
    # 归一化后欧氏距离与余弦距离单调等价，KMeans/轮廓系数口径与论文一致
    vectors = get_model().encode(questions, show_progress_bar=False,
                                 normalize_embeddings=True)
    best_k = min_clusters
    best_score = -1
    for k in range(min_clusters, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        labels = kmeans.fit_predict(vectors)
        if len(set(labels)) > 1:
            score = silhouette_score(vectors, labels, metric='cosine')
            if score > best_score:
                best_score = score
                best_k = k
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(vectors)
    return best_k, labels, vectors


def extract_cluster_topic(cluster_questions, llm):
    if not cluster_questions:
        return "未命名"
    prompt = f"以下问题属于同一类别，请用最简短的关键词（不超过8个字）概括核心知识点，只输出关键词：\n" + "\n".join(
        cluster_questions[:3])
    response = llm.invoke(prompt)
    topic = response.content.strip() if hasattr(response, 'content') else str(response).strip()
    topic = topic.replace('\n', ' ').replace('。', '').replace('，', '').replace('"', '').replace("'", "")
    if len(topic) > 20:
        topic = topic[:20]
    return topic


def generate_advice(topic, llm):
    prompt = f"用户对「{topic}」知识掌握薄弱，请用一句话给出简短学习建议（不超过30字）。只输出建议文本。"
    response = llm.invoke(prompt)
    advice = response.content.strip() if hasattr(response, 'content') else str(response).strip()
    if advice.startswith('{') or advice.startswith('['):
        advice = f"建议学习 {topic} 相关知识。"
    return advice


def analyze_user(user_id: str, llm):
    qa_pairs = fetch_user_qa_pairs(user_id, llm, days=30)
    if len(qa_pairs) < 5:
        print(f"用户 {user_id} 问题不足5条，跳过聚类")
        return
    questions = [q for q, _ in qa_pairs]
    k, labels, vectors = cluster_questions(questions)
    if k is None:
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM user_weakness WHERE user_id = ?", (user_id,))
    for cluster_id in range(k):
        indices = [i for i, label in enumerate(labels) if label == cluster_id]
        cluster_qas = [qa_pairs[i] for i in indices]
        cluster_questions_text = [q for q, _ in cluster_qas]
        topic = extract_cluster_topic(cluster_questions_text, llm)
        advice = generate_advice(topic, llm)
        # 每个类别最多保存3个样本
        sample_qas = cluster_qas[:5]
        sample_data = [{"q": q, "a": a} for q, a in sample_qas]
        questions_json = json.dumps(sample_data, ensure_ascii=False)
        cursor.execute(
            "INSERT INTO user_weakness (user_id, cluster_id, topic, questions, advice) VALUES (?, ?, ?, ?, ?)",
            (user_id, cluster_id, topic, questions_json, advice)
        )
    conn.commit()
    conn.close()
    print(f"用户 {user_id} 聚类完成，共 {k} 个簇")


def analyze_all_users(llm):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT user_id FROM conversations")
    users = cursor.fetchall()
    conn.close()
    for (user_id,) in users:
        analyze_user(user_id, llm)


if __name__ == "__main__":
    from Common.llm import llm

    analyze_all_users(llm)