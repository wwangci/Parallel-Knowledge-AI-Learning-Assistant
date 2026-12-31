# Common/hybrid.py
"""混合检索的纯逻辑部分：分词 + RRF 融合。

独立成模块是为了能脱离向量库/模型做单元测试。
中文分词优先 jieba；未安装时退化为「英文词 + 中文二元组」，
对 MPI/OpenMP/CUDA 这类术语和中文短语都够用。
"""
import re
from typing import List, Sequence, TypeVar

try:
    import jieba  # type: ignore

    _HAS_JIEBA = True
except Exception:  # pragma: no cover - 环境差异
    jieba = None
    _HAS_JIEBA = False

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-]*|\d+(?:\.\d+)?")
_CJK_RE = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> List[str]:
    """把文本切成 BM25 用的 token 列表（小写化）。"""
    if not text:
        return []
    if _HAS_JIEBA:
        return [t.strip().lower() for t in jieba.lcut(text) if t.strip()]
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    for seg in _CJK_RE.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return tokens


T = TypeVar("T")


def rrf_fuse(rankings: Sequence[Sequence[T]], k: int = 60, limit: int = None) -> List[T]:
    """Reciprocal Rank Fusion：按各路排名倒数求和融合。

    rankings: 多路已排序结果（如 [dense_docs, bm25_docs]），元素需可哈希
    或以 id() 区分——这里用 id() 做键，同一对象在多路出现时分数累加。
    """
    scores = {}
    items = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            key = id(item)
            items[key] = item
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(items.values(), key=lambda it: scores[id(it)], reverse=True)
    return fused[:limit] if limit else fused
