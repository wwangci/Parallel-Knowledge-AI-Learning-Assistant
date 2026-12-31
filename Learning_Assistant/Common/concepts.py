# -*- coding: utf-8 -*-
"""
预置概念表（薄弱点系统一期）。

设计原则（复试讲解口径）：
- 概念来自《并行计算导论》教材结构，预先固定，不由 LLM 自由生成；
  LLM 只负责把用户问题标注到表内概念，避免主题漂移和同义概念重复。
- 每条概念含：id（英文 slug）、中文名、所属章节、先修概念 id、关键词别名。
- 先修关系构成 DAG，学习路径可按拓扑序推荐；单测校验无环、引用完整。
- 三态语义不在本表：未出现在 concept_mastery 中的概念 = 未探索（灰），
  绝不因"没问过"判薄弱。
"""

# (id, 名称, 章节, 先修id列表, 别名列表)
_RAW = [
    # ---- 第1章 并行计算概述 ----
    ("parallel-computing", "并行计算", "并行计算概述", [], ["parallel computing"]),
    ("parallelism", "并行性", "并行计算概述", ["parallel-computing"], []),
    ("concurrency", "并发", "并行计算概述", ["parallel-computing"], ["concurrency", "并发与并行"]),
    ("data-parallelism", "数据并行", "并行计算概述", ["parallelism"], ["数据并行性"]),
    ("task-parallelism", "任务并行", "并行计算概述", ["parallelism"], ["功能并行", "任务并行性"]),
    ("flynn-taxonomy", "Flynn分类法", "并行计算概述", ["parallel-computing"],
     ["flynn", "sisd", "simd", "misd", "mimd"]),
    ("simd", "SIMD", "并行计算概述", ["flynn-taxonomy"], ["单指令多数据"]),
    ("mimd", "MIMD", "并行计算概述", ["flynn-taxonomy"], ["多指令多数据"]),
    ("granularity", "并行粒度", "并行计算概述", ["parallelism"], ["粒度", "细粒度", "粗粒度"]),

    # ---- 第2章 并行计算机体系结构 ----
    ("shared-memory", "共享存储", "并行计算机体系结构", ["parallel-computing"],
     ["共享内存", "shared memory"]),
    ("distributed-memory", "分布式存储", "并行计算机体系结构", ["parallel-computing"],
     ["分布存储", "distributed memory"]),
    ("smp", "共享存储多处理机", "并行计算机体系结构", ["shared-memory"],
     ["smp", "对称多处理", "共享存储多处理机系统"]),
    ("numa", "NUMA", "并行计算机体系结构", ["shared-memory"], ["非一致存储访问"]),
    ("cluster", "机群系统", "并行计算机体系结构", ["distributed-memory"], ["集群", "cluster"]),
    ("mpp", "大规模并行处理机", "并行计算机体系结构", ["distributed-memory"], ["mpp"]),
    ("interconnection-network", "互连网络", "并行计算机体系结构", ["parallel-computing"],
     ["互联网络", "网络拓扑"]),
    ("hypercube", "超立方体网络", "并行计算机体系结构", ["interconnection-network"], ["超立方"]),
    ("mesh-network", "网格网络", "并行计算机体系结构", ["interconnection-network"], ["mesh", "二维网格"]),
    ("cache-coherence", "缓存一致性", "并行计算机体系结构", ["shared-memory"],
     ["cache一致性", "一致性协议", "mesi"]),
    ("memory-consistency", "存储一致性模型", "并行计算机体系结构", ["shared-memory"],
     ["内存一致性", "一致性模型"]),
    ("multicore", "多核处理器", "并行计算机体系结构", ["smp"], ["多核", "众核"]),
    ("gpu-architecture", "GPU体系结构", "并行计算机体系结构", ["simd"],
     ["gpu", "图形处理器", "流多处理器", "sm"]),

    # ---- 第3章 并行计算性能评测 ----
    ("speedup", "加速比", "并行计算性能评测", ["parallel-computing"], ["speedup", "加速性能"]),
    ("efficiency", "并行效率", "并行计算性能评测", ["speedup"], ["效率", "efficiency"]),
    ("amdahl-law", "Amdahl定律", "并行计算性能评测", ["speedup"],
     ["amdahl", "阿姆达尔", "安达尔定律"]),
    ("gustafson-law", "Gustafson定律", "并行计算性能评测", ["amdahl-law"],
     ["gustafson", "古斯塔夫森", "加速比定律"]),
    ("scalability", "可扩展性", "并行计算性能评测", ["efficiency"], ["扩展性", "scalability"]),
    ("isoefficiency", "等效率度量", "并行计算性能评测", ["scalability", "efficiency"],
     ["等效率", "isoefficiency"]),
    ("overhead", "并行开销", "并行计算性能评测", ["speedup"], ["额外开销", "overhead"]),
    ("load-balance", "负载均衡", "并行计算性能评测", ["parallelism"],
     ["负载平衡", "load balance", "负载不均"]),
    ("communication-overhead", "通信开销", "并行计算性能评测", ["overhead"], ["通信代价"]),
    ("computation-communication-ratio", "计算通信比", "并行计算性能评测",
     ["communication-overhead"], ["计算/通信比"]),
    ("cost-optimal", "代价最优", "并行计算性能评测", ["efficiency"], ["成本最优", "代价"]),
    ("benchmark", "性能基准测试", "并行计算性能评测", ["speedup"], ["benchmark", "基准程序"]),

    # ---- 第4章 并行算法设计基础 ----
    ("pcam", "PCAM设计方法", "并行算法设计基础", ["parallelism"],
     ["pcam", "划分通信组合映射"]),
    ("partitioning", "任务划分", "并行算法设计基础", ["pcam"], ["划分", "域分解", "数据划分"]),
    ("communication-design", "通信设计", "并行算法设计基础", ["pcam"], ["通信模式"]),
    ("agglomeration", "任务组合", "并行算法设计基础", ["pcam", "granularity"], ["组合", "凝聚"]),
    ("mapping", "处理器映射", "并行算法设计基础", ["pcam", "load-balance"], ["映射"]),
    ("domain-decomposition", "区域分解", "并行算法设计基础", ["partitioning"],
     ["区域分解法", "domain decomposition"]),
    ("functional-decomposition", "功能分解", "并行算法设计基础", ["partitioning"], []),
    ("divide-and-conquer", "分治策略", "并行算法设计基础", ["parallelism"], ["分治"]),
    ("pipeline-parallel", "流水线并行", "并行算法设计基础", ["task-parallelism"], ["流水线"]),
    ("master-worker", "主从模式", "并行算法设计基础", ["task-parallelism"],
     ["主从", "master-worker", "主-从"]),
    ("spmd", "SPMD模式", "并行算法设计基础", ["data-parallelism"], ["spmd", "单程序多数据"]),
    ("collective-communication", "集合通信", "并行算法设计基础", ["communication-design"],
     ["集体通信", "collective"]),
    ("broadcast", "广播", "并行算法设计基础", ["collective-communication"], ["broadcast"]),
    ("reduction", "归约", "并行算法设计基础", ["collective-communication"],
     ["reduction", "规约", "allreduce"]),
    ("prefix-sum", "前缀计算", "并行算法设计基础", ["collective-communication"],
     ["前缀和", "扫描", "scan", "prefix"]),
    ("synchronization", "同步", "并行算法设计基础", ["concurrency"],
     ["synchronization", "屏障", "barrier", "锁", "互斥"]),
    ("deadlock", "死锁", "并行算法设计基础", ["synchronization"], ["deadlock"]),
    ("race-condition", "竞态条件", "并行算法设计基础", ["synchronization", "shared-memory"],
     ["竞争条件", "数据竞争", "race"]),

    # ---- 第5章 并行编程模型 ----
    ("shared-memory-model", "共享存储编程模型", "并行编程模型", ["shared-memory"], []),
    ("thread", "线程", "并行编程模型", ["concurrency"], ["thread", "多线程"]),
    ("openmp", "OpenMP", "并行编程模型", ["shared-memory-model", "thread"], ["openmp"]),
    ("openmp-directive", "OpenMP指导语句", "并行编程模型", ["openmp"],
     ["parallel for", "制导语句", "pragma"]),
    ("openmp-schedule", "OpenMP调度策略", "并行编程模型", ["openmp", "load-balance"],
     ["schedule", "静态调度", "动态调度"]),
    ("pthread", "Pthreads", "并行编程模型", ["thread"], ["pthread", "posix线程"]),
    ("message-passing", "消息传递模型", "并行编程模型", ["distributed-memory"],
     ["消息传递", "message passing"]),
    ("mpi", "MPI", "并行编程模型", ["message-passing"], ["mpi", "消息传递接口"]),
    ("mpi-point-to-point", "MPI点对点通信", "并行编程模型", ["mpi"],
     ["点对点", "mpi_send", "mpi_recv", "send/recv"]),
    ("mpi-collective", "MPI集合通信", "并行编程模型", ["mpi", "collective-communication"],
     ["mpi_bcast", "mpi_reduce", "mpi_allreduce", "mpi_gather", "mpi_scatter"]),
    ("mpi-communicator", "MPI通信域", "并行编程模型", ["mpi"], ["通信子", "communicator", "rank"]),
    ("mpi-nonblocking", "MPI非阻塞通信", "并行编程模型", ["mpi-point-to-point"],
     ["非阻塞", "mpi_isend", "mpi_irecv"]),
    ("data-parallel-model", "数据并行编程模型", "并行编程模型", ["data-parallelism"], []),
    ("cuda", "CUDA", "并行编程模型", ["data-parallel-model", "gpu-architecture"], ["cuda"]),
    ("cuda-kernel", "CUDA核函数", "并行编程模型", ["cuda"], ["核函数", "kernel", "线程块", "block", "grid"]),
    ("cuda-memory", "CUDA存储层次", "并行编程模型", ["cuda"],
     ["共享内存cuda", "全局内存", "寄存器", "cuda内存"]),
    ("heterogeneous-computing", "异构计算", "并行编程模型", ["gpu-architecture"],
     ["异构", "cpu+gpu"]),
    ("opencl", "OpenCL", "并行编程模型", ["heterogeneous-computing"], ["opencl"]),
    ("mapreduce", "MapReduce", "并行编程模型", ["data-parallel-model"], ["mapreduce", "hadoop"]),

    # ---- 第6章 典型并行算法 ----
    ("parallel-sorting", "并行排序", "典型并行算法", ["partitioning"], ["并行排序算法"]),
    ("parallel-quicksort", "并行快速排序", "典型并行算法", ["parallel-sorting", "divide-and-conquer"],
     ["并行快排"]),
    ("parallel-bucket-sort", "并行桶排序", "典型并行算法", ["parallel-sorting"], ["桶排序"]),
    ("bitonic-sort", "双调排序", "典型并行算法", ["parallel-sorting", "simd"], ["双调", "bitonic"]),
    ("matrix-multiplication", "矩阵乘法并行算法", "典型并行算法", ["domain-decomposition"],
     ["矩阵乘法", "矩阵运算", "cannon", "fox算法"]),
    ("matrix-vector", "矩阵向量乘法", "典型并行算法", ["domain-decomposition"], ["矩阵向量"]),
    ("linear-equations", "线性方程组并行求解", "典型并行算法", ["matrix-multiplication"],
     ["高斯消去", "线性方程组"]),
    ("fft-parallel", "并行FFT", "典型并行算法", ["divide-and-conquer"], ["fft", "快速傅里叶"]),
    ("graph-algorithms", "并行图算法", "典型并行算法", ["partitioning"], ["图算法"]),
    ("parallel-search", "并行搜索", "典型并行算法", ["divide-and-conquer"], ["并行查找", "搜索"]),
    ("dynamic-programming-parallel", "并行动态规划", "典型并行算法", ["partitioning"],
     ["动态规划"]),
    ("numerical-integration", "数值积分并行计算", "典型并行算法", ["partitioning"],
     ["数值积分", "梯形法"]),
    ("monte-carlo", "蒙特卡洛并行方法", "典型并行算法", ["data-parallelism"], ["蒙特卡洛"]),

    # ---- 第7章 并行程序调试与优化 ----
    ("parallel-debugging", "并行程序调试", "并行程序调试与优化", ["race-condition", "deadlock"],
     ["调试", "debug"]),
    ("performance-profiling", "性能剖析", "并行程序调试与优化", ["benchmark"],
     ["性能分析", "profiling", "热点"]),
    ("communication-optimization", "通信优化", "并行程序调试与优化", ["communication-overhead"],
     ["减少通信", "通信与计算重叠"]),
    ("locality", "数据局部性", "并行程序调试与优化", ["cache-coherence"],
     ["局部性", "cache命中"]),
    ("false-sharing", "伪共享", "并行程序调试与优化", ["cache-coherence", "shared-memory"],
     ["false sharing"]),
    ("vectorization", "向量化", "并行程序调试与优化", ["simd"], ["向量化", "avx", "simd优化"]),
    ("load-balancing-optimization", "负载均衡优化", "并行程序调试与优化", ["load-balance"],
     ["动态负载均衡", "工作窃取", "work stealing"]),
]

CONCEPTS = [
    {"id": cid, "name": name, "chapter": chapter,
     "prerequisites": list(prereqs), "aliases": list(aliases)}
    for cid, name, chapter, prereqs, aliases in _RAW
]

CONCEPT_BY_ID = {c["id"]: c for c in CONCEPTS}
TOTAL_CONCEPTS = len(CONCEPTS)


def chapters():
    """按出现顺序返回章节列表。"""
    seen = []
    for c in CONCEPTS:
        if c["chapter"] not in seen:
            seen.append(c["chapter"])
    return seen
