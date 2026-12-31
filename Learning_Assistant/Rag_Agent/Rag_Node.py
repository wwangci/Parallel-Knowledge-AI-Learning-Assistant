# Rag_Agent/Rag_Node.py
"""教材 RAG 检索层：dense 向量 + BM25 关键词混合召回，RRF 融合，
cross-encoder 精排。接口 rag_search(query, top_k) 与 v1 保持一致。

模型可配置（第 10 项）：环境变量 EMBED_MODEL_NAME / RERANKER_MODEL_NAME
可切换到 BAAI/bge-m3 与 BAAI/bge-reranker-v2-m3；默认仍为 v1 模型，
换模型必须先跑 rebuild_index.py 重建索引（维度不同，旧索引不可混用）。
"""
import os
import threading
from pathlib import Path
from typing import List

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from Common.citations import format_doc_with_citation
from Common.hybrid import rrf_fuse, tokenize

# ======== 路径与模型配置（基于文件位置，不再写死盘符） ========
LEARNING_ASSISTANT_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = os.environ.get(
    "VECTOR_DB_DIR", str(LEARNING_ASSISTANT_DIR / "db"))
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL_NAME", "sentence-transformers/all-mpnet-base-v2")
RERANKER_MODEL = os.environ.get(
    "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# 混合检索开关：HYBRID_SEARCH=0 时退化为纯 dense（做消融对比用）
HYBRID_SEARCH = os.environ.get("HYBRID_SEARCH", "1") != "0"

_embeddings = None
_vectorstore = None
_reranker = None
_bm25 = None
_bm25_docs = None
# RLock 可重入，避免 get_vectorstore 嵌套调用 get_embeddings 时死锁
_init_lock = threading.RLock()


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        with _init_lock:
            if _embeddings is None:
                print(f"[RAG] 加载Embedding模型 {EMBED_MODEL} ...")
                _embeddings = HuggingFaceEmbeddings(
                    model_name=EMBED_MODEL,
                    model_kwargs={"device": "cpu"},
                    # 归一化使内积/欧氏与余弦口径一致，bge-m3 官方也推荐
                    encode_kwargs={"normalize_embeddings": True},
                )
                print("[RAG] Embedding模型加载完成")
    return _embeddings


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        with _init_lock:
            if _vectorstore is None:
                print("[RAG] 加载向量数据库...")
                try:
                    _vectorstore = FAISS.load_local(
                        VECTOR_DB_DIR,
                        get_embeddings(),
                        allow_dangerous_deserialization=True,
                    )
                    print("[RAG] 向量数据库加载成功")
                except Exception as e:
                    print(f"[RAG] 向量数据库加载失败: {e}")
                    _vectorstore = FAISS.from_texts(
                        ["向量数据库加载失败"], get_embeddings())
    return _vectorstore


def get_reranker():
    global _reranker
    if _reranker is None:
        with _init_lock:
            if _reranker is None:
                print(f"[RAG] 加载Reranker模型 {RERANKER_MODEL} ...")
                _reranker = CrossEncoder(RERANKER_MODEL, device="cpu")
                print("[RAG] Reranker模型加载完成")
    return _reranker


def _get_bm25():
    """从 FAISS docstore 里的全部 chunk 建 BM25 索引（懒加载，进程内缓存）。

    rank_bm25 未安装时返回 (False, [])，混合检索自动退化为纯 dense，
    不让缺一个可选依赖就整站起不来。
    """
    global _bm25, _bm25_docs
    if _bm25 is not None:
        return _bm25, _bm25_docs
    with _init_lock:
        if _bm25 is not None:
            return _bm25, _bm25_docs
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            print("[RAG] rank_bm25 未安装，混合检索退化为纯向量")
            _bm25, _bm25_docs = False, []
            return _bm25, _bm25_docs
        store = get_vectorstore()
        docs = list(store.docstore._dict.values())
        _bm25_docs = docs
        _bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])
        print(f"[RAG] BM25 索引建成，共 {len(docs)} 个 chunk")
        return _bm25, _bm25_docs


def _bm25_search(query: str, k: int) -> List[Document]:
    bm25, docs = _get_bm25()
    if not bm25 or not docs:
        return []
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked[:k] if scores[i] > 0]


# ======== 核心检索函数 ========
def rag_search(query: str, top_k: int = 3, use_reranker: bool = True) -> List[Document]:
    """混合检索：dense 与 BM25 各召回 2*top_k，RRF 融合后 cross-encoder 精排。"""
    vectorstore = get_vectorstore()
    dense_docs = vectorstore.similarity_search(query, k=top_k * 2)
    if HYBRID_SEARCH:
        bm25_docs = _bm25_search(query, k=top_k * 2)
        # 同一 chunk 对象在两路中是同一实例，RRF 按 id 累加分数
        candidates = rrf_fuse([dense_docs, bm25_docs], limit=top_k * 3)
    else:
        candidates = dense_docs
    if not candidates:
        return []
    if use_reranker and len(candidates) > 1:
        reranker = get_reranker()
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = reranker.predict(pairs)
        scored_docs = sorted(zip(scores, candidates),
                             key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[:top_k]]
    return candidates[:top_k]


# ======== 兼容原有工具函数 ========
@tool
def retrieve_concept(query: str) -> str:
    """使用 RAG 返回最相关的知识片段（带章节/页码引用头）"""
    docs = rag_search(query, top_k=3, use_reranker=True)
    if not docs:
        return "未找到相关内容"
    formatted = [format_doc_with_citation(doc, i + 1)
                 for i, doc in enumerate(docs)]
    return (f"查询：{query}\n找到 {len(formatted)} 个结果\n" + "=" * 50
            + "\n" + "\n".join(formatted) + "\n" + "=" * 50)


# ======== 启动时预热加载（RAG_PRELOAD=0 可关闭，测试/脚本场景用） ========
if os.environ.get("RAG_PRELOAD", "1") != "0":
    print("[系统预热] 开始加载 RAG 相关模型...")
    get_vectorstore()
    get_reranker()
    print("[系统预热] RAG 模型加载完毕")
