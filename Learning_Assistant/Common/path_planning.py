# Common/path_planning.py
"""学习路径参数提取 + 先修关系拓扑排序（纯逻辑，可单测）。

实现程度说明：先修关系是内置的领域常识表（简化版），不是从教材
自动抽取的完整知识图谱；拓扑排序保证「先修在前」，环路时降级为原序。
"""
import re
from typing import Dict, List, Optional, Tuple

_LEVEL_PATTERNS = [
    ("advanced", r"高级|专家|深入|进阶高手|有经验"),
    ("intermediate", r"中级|进阶|有基础|学过|用过"),
    ("beginner", r"初学|入门|零基础|新手|小白|刚开始"),
]
_DURATION_RE = re.compile(r"(\d+\s*(?:天|周|个月|月|年)|[一二三四五六七八九十两半]+\s*(?:天|周|个月|月|年))")

# 主题关键词 -> 建议先修顺序（由浅入深）
PREREQUISITE_CHAINS: Dict[str, List[str]] = {
    "cuda": ["并行计算基础", "GPU体系结构", "CUDA编程模型", "CUDA内存层次", "CUDA性能优化"],
    "openmp": ["并行计算基础", "共享内存模型", "OpenMP指令", "同步与负载均衡", "OpenMP性能调优"],
    "mpi": ["并行计算基础", "分布式内存模型", "MPI点对点通信", "MPI集体通信", "MPI性能优化"],
    "并行": ["并行计算基础", "并行编程模型", "并行算法设计", "性能分析与优化"],
}


def extract_level_duration(text: str) -> Tuple[Optional[str], Optional[str]]:
    """从用户问题里提取水平与期望时长，提取不到返回 None。"""
    level = None
    for name, pattern in _LEVEL_PATTERNS:
        if re.search(pattern, text or ""):
            level = name
            break
    m = _DURATION_RE.search(text or "")
    duration = m.group(1).replace(" ", "") if m else None
    return level, duration


def prerequisite_order(topic: str) -> List[str]:
    """按主题匹配先修链，返回拓扑序的学习阶段建议；无匹配返回空表。"""
    lowered = (topic or "").lower()
    for key, chain in PREREQUISITE_CHAINS.items():
        if key in lowered:
            return topological_sort(chain, {chain[i]: [chain[i - 1]] for i in range(1, len(chain))})
    return []


def topological_sort(items: List[str], prereqs: Dict[str, List[str]]) -> List[str]:
    """Kahn 拓扑排序：prereqs[x] 是 x 的先修项。环路时剩余项按原序追加。"""
    remaining = list(items)
    done: List[str] = []
    done_set = set()
    while remaining:
        progressed = False
        for item in list(remaining):
            deps = [d for d in prereqs.get(item, []) if d in items]
            if all(d in done_set for d in deps):
                done.append(item)
                done_set.add(item)
                remaining.remove(item)
                progressed = True
        if not progressed:  # 有环，降级
            done.extend(remaining)
            break
    return done
