import os
import time
from typing import List, Optional
from langchain.tools import tool
from Rag_Agent.Rag_Node import rag_search
from Common.citations import citation_label

# 常见问题解决方案库（作为兜底）
COMMON_SOLUTIONS = {
    "cuda_error": {
        "常见CUDA错误": {
            "out of memory": {
                "原因": [
                    "GPU内存不足",
                    "内存泄漏",
                    "批处理大小过大",
                    "未释放临时内存"
                ],
                "解决方案": [
                    "减小批处理大小",
                    "使用内存池",
                    "检查内存释放",
                    "使用混合精度训练"
                ]
            },
            "unspecified launch failure": {
                "原因": [
                    "内核参数错误",
                    "线程配置无效",
                    "内存访问越界",
                    "硬件不支持的特性"
                ],
                "解决方案": [
                    "检查内核参数",
                    "验证线程配置",
                    "使用cuda-memcheck工具",
                    "检查GPU计算能力"
                ]
            }
        }
    },
    "openmp_error": {
        "常见OpenMP问题": {
            "负载不均衡": {
                "表现": "某些线程先完成，其他线程还在工作",
                "解决方案": [
                    "使用dynamic调度",
                    "调整chunk大小",
                    "手动任务划分",
                    "使用负载均衡算法"
                ]
            },
            "数据竞争": {
                "表现": "多次运行结果不一致",
                "解决方案": [
                    "添加critical区域",
                    "使用原子操作",
                    "私有化变量",
                    "重新设计数据访问模式"
                ]
            }
        }
    },
    "mpi_error": {
        "常见MPI问题": {
            "死锁": {
                "表现": "程序挂起不继续执行",
                "原因": [
                    "发送接收不匹配",
                    "顺序依赖错误",
                    "集体通信不一致"
                ],
                "解决方案": [
                    "使用MPI_Sendrecv",
                    "检查通信顺序",
                    "确保所有进程调用相同的集体通信",
                    "使用非阻塞通信"
                ]
            },
            "性能问题": {
                "表现": "并行加速比不理想",
                "解决方案": [
                    "减少通信频率",
                    "增大消息大小",
                    "使用非阻塞重叠计算通信",
                    "优化进程拓扑"
                ]
            }
        }
    }
}


@tool
def answer_technical_question(question: str, context: Optional[str] = None) -> str:
    """
    回答并行计算领域的技术问题。

    参数:
        question: 用户的技术问题
        context: 可选的上下文信息（如错误信息、代码片段等）

    返回:
        详细的技术解答，可能包括：概念解释、原因分析、解决方案、代码示例等
    """
    start_time = time.time()

    try:
        # 1. 如果有上下文，组合查询
        full_query = question
        if context:
            full_query = f"{question}\n\n上下文信息：{context}"

        # 2. 从知识库检索相关信息
        docs = rag_search(full_query, top_k=3)

        # 3. 构建详细回答
        output = f"# 问题解答：{question}\n\n"

        if context:
            output += f"**上下文信息**：{context}\n\n"

        # 4. 如果有检索结果，整合到回答中
        if docs:
            output += "## 从知识库检索到的相关信息\n\n"

            relevant_info = []
            for i, doc in enumerate(docs, 1):
                content = doc.page_content.strip()
                preview = content[:200] + "..." if len(content) > 200 else content
                relevant_info.append(
                    f"{i}. {citation_label(doc.metadata, i)}\n   **内容**：{preview}\n")

            output += "\n".join(relevant_info) + "\n\n"

        # 5. 基于问题类型提供针对性解答
        question_lower = question.lower()

        # 检查是否是常见问题类型
        if any(keyword in question_lower for keyword in ["错误", "error", "问题", "bug", "失败", "fail"]):
            output += _add_error_solution_section(question_lower)
        elif any(keyword in question_lower for keyword in ["区别", "不同", "差异", "vs", "比较"]):
            output += _add_comparison_section(question_lower)
        elif any(keyword in question_lower for keyword in ["如何", "怎么", "how to", "实现", "步骤"]):
            output += _add_implementation_section(question_lower)
        else:
            # 一般性概念解释
            output += _add_concept_explanation_section(question_lower)

        # 6. 添加实用建议部分
        output += "## 实用建议\n\n"
        output += "1. **调试技巧**：使用工具如cuda-memcheck、gdb、MPI调试器\n"
        output += "2. **性能分析**：使用Nsight、Vampir、HPCToolkit等性能分析工具\n"
        output += "3. **代码审查**：检查内存管理、同步点、通信模式\n"
        output += "4. **简化测试**：创建最小可复现示例(MRE)进行调试\n"
        output += "5. **社区求助**：在Stack Overflow、相关论坛提供完整上下文\n\n"

        # 7. 添加进一步学习资源
        output += "## 进一步学习\n\n"
        output += "- **官方文档**：NVIDIA CUDA、OpenMP、MPI官方文档\n"
        output += "- **经典书籍**：《并行程序设计》、《CUDA编程指南》\n"
        output += "- **在线课程**：Coursera并行计算专项课程、Udacity GPU编程\n"
        output += "- **实践项目**：尝试实现经典并行算法(如矩阵乘法、排序)\n"

        end_time = time.time()
        print(f"技术问题解答完成，耗时: {end_time - start_time:.2f}秒")

        return output

    except Exception as e:
        end_time = time.time()
        print(f"问题解答失败，耗时: {end_time - start_time:.2f}秒，错误: {e}")
        return f"## 解答问题时出错\n\n错误信息：{str(e)}\n\n请尝试重新提问或提供更多上下文信息。"


@tool
def search_detailed_explanations(topic: str, aspect: str = "all") -> str:
    """
    搜索特定主题的详细解释和深度分析。

    参数:
        topic: 搜索主题，如"CUDA内存模型"、"MPI通信模式"
        aspect: 具体方面，可选值："concept"（概念）、
                "implementation"（实现）、"optimization"（优化）、"all"（全部）

    返回:
        关于该主题的深度解释和分析
    """
    start_time = time.time()

    try:
        # 构建详细查询
        aspect_keywords = {
            "concept": "概念 定义 原理 理论基础",
            "implementation": "实现 代码 示例 编程",
            "optimization": "优化 性能 调优 最佳实践",
            "all": "详解 深入 分析 全面"
        }

        keywords = aspect_keywords.get(aspect.lower(), "详解 分析")
        search_query = f"{topic} {keywords}"

        # 从知识库检索
        docs = rag_search(search_query, top_k=4)

        # 构建深度解释
        output = f"# 深度解析：{topic}\n\n"
        output += f"**解析重点**：{aspect_keywords.get(aspect, '全方位分析')}\n\n"

        if docs:
            output += "## 知识库相关内容\n\n"

            organized_content = {"概念": [], "实现": [], "优化": [], "其他": []}

            for doc in docs:
                content = doc.page_content.strip()
                source = doc.metadata.get("source", "知识库")

                # 简单分类内容
                category = "其他"
                if any(word in content.lower() for word in ["定义", "概念", "原理", "理论"]):
                    category = "概念"
                elif any(word in content.lower() for word in ["代码", "实现", "示例", "程序"]):
                    category = "实现"
                elif any(word in content.lower() for word in ["优化", "性能", "加速", "效率"]):
                    category = "优化"

                # 格式化内容（带章节/页码引用头）
                item = f"- {citation_label(doc.metadata, len(organized_content[category]) + 1)}\n"
                item += f"  **内容摘要**：{content[:150]}...\n"
                organized_content[category].append(item)

            # 按类别输出
            for category, items in organized_content.items():
                if items and (aspect == "all" or aspect == category.lower()[:3]):
                    output += f"### {category}\n\n"
                    output += "\n".join(items[:3]) + "\n\n"

        # 添加系统性分析
        output += "## 系统性分析\n\n"

        if "内存" in topic:
            output += _add_memory_analysis(topic)
        elif "通信" in topic or "mpi" in topic.lower():
            output += _add_communication_analysis(topic)
        elif "并行" in topic or "并发" in topic:
            output += _add_parallelism_analysis(topic)
        else:
            output += "### 核心要点\n\n"
            output += "1. **理解基础原理**：深入理解底层工作机制\n"
            output += "2. **掌握典型模式**：学习常见的设计模式和使用场景\n"
            output += "3. **实践验证**：通过实验验证理论理解\n"
            output += "4. **性能调优**：基于性能分析进行针对性优化\n\n"

        # 添加进阶思考
        output += "## 进阶思考\n\n"
        output += "1. **与其他技术的关联**：思考该主题如何与其他并行技术结合\n"
        output += "2. **应用场景分析**：在哪些实际应用中该技术特别重要\n"
        output += "3. **发展趋势**：了解该领域的最新研究和发展方向\n"
        output += "4. **局限性认识**：理解该技术的限制和适用边界\n"

        end_time = time.time()
        print(f"深度解析生成完成，耗时: {end_time - start_time:.2f}秒")

        return output

    except Exception as e:
        end_time = time.time()
        print(f"深度解析失败，耗时: {end_time - start_time:.2f}秒，错误: {e}")
        return f"## 解析生成失败\n\n错误信息：{str(e)}"


# ========== 辅助函数 ==========

def _add_error_solution_section(question: str) -> str:
    """添加错误解决方案部分"""
    section = "## 问题诊断与解决方案\n\n"

    if "cuda" in question:
        section += "### CUDA相关问题\n\n"
        section += "1. **检查GPU状态**：使用`nvidia-smi`确认GPU可用\n"
        section += "2. **验证环境配置**：确保CUDA版本与驱动兼容\n"
        section += "3. **内存错误排查**：使用`cuda-memcheck`检测内存问题\n"
        section += "4. **内核参数检查**：验证线程块和网格大小设置\n"
    elif "openmp" in question:
        section += "### OpenMP相关问题\n\n"
        section += "1. **环境变量检查**：确认OMP_NUM_THREADS等设置\n"
        section += "2. **数据竞争检测**：使用线程检查工具如Intel Inspector\n"
        section += "3. **负载均衡优化**：调整调度策略和chunk大小\n"
    elif "mpi" in question:
        section += "### MPI相关问题\n\n"
        section += "1. **通信匹配检查**：确保发送接收操作配对正确\n"
        section += "2. **死锁分析**：检查通信顺序和依赖关系\n"
        section += "3. **进程拓扑验证**：确认进程映射和通信模式\n"

    section += "\n"
    return section


def _add_comparison_section(question: str) -> str:
    """添加对比分析部分"""
    section = "## 对比分析\n\n"

    # 常见对比主题
    comparisons = {
        "cuda": {
            "items": ["共享内存 vs 全局内存", "线程块 vs 网格", "同步 vs 异步"],
            "aspects": ["访问速度", "使用场景", "编程复杂度"]
        },
        "openmp": {
            "items": ["static vs dynamic调度", "critical vs atomic", "task vs section"],
            "aspects": ["性能特点", "适用场景", "实现难度"]
        }
    }

    section += "### 对比维度建议\n\n"
    section += "1. **性能特征**：在不同场景下的性能表现\n"
    section += "2. **使用复杂度**：编程难度和调试难度\n"
    section += "3. **适用场景**：最适合的应用场景\n"
    section += "4. **资源需求**：内存、计算资源需求\n"
    section += "5. **可扩展性**：随着问题规模扩大的表现\n\n"

    return section


def _add_implementation_section(question: str) -> str:
    """添加实现指导部分"""
    section = "## 实现步骤指导\n\n"

    section += "### 通用实现流程\n\n"
    section += "1. **需求分析**：明确要解决的问题和目标\n"
    section += "2. **算法设计**：设计合适的并行算法\n"
    section += "3. **模型选择**：选择合适的并行编程模型\n"
    section += "4. **原型实现**：实现基础版本\n"
    section += "5. **性能优化**：基于性能分析进行优化\n"
    section += "6. **测试验证**：功能测试和性能验证\n\n"

    if "代码" in question or "示例" in question:
        section += "### 代码示例要点\n\n"
        section += "```cpp\n// 示例代码结构\n// 1. 初始化并行环境\n// 2. 数据分配和初始化\n// 3. 并行计算核心\n// 4. 结果收集和验证\n// 5. 资源清理\n```\n\n"

    return section


def _add_concept_explanation_section(question: str) -> str:
    """添加概念解释部分"""
    section = "## 概念解析\n\n"

    section += "### 理解要点\n\n"
    section += "1. **核心定义**：准确理解概念的基本定义\n"
    section += "2. **工作原理**：理解其背后的工作机制\n"
    section += "3. **应用价值**：了解其实用价值和意义\n"
    section += "4. **相关概念**：理解与其他概念的关联\n\n"

    section += "### 学习方法\n\n"
    section += "1. **从具体到抽象**：通过实例理解抽象概念\n"
    section += "2. **对比学习**：与相似或相关概念对比\n"
    section += "3. **实践验证**：通过编程实践加深理解\n"
    section += "4. **多维理解**：从不同角度理解同一概念\n\n"

    return section


def _add_memory_analysis(topic: str) -> str:
    """内存相关分析"""
    analysis = "### 内存层次与访问优化\n\n"
    analysis += "1. **层次结构理解**：寄存器 → 共享内存 → L1/L2缓存 → 全局内存 → 主机内存\n"
    analysis += "2. **访问模式优化**：合并访问、bank冲突避免、数据复用\n"
    analysis += "3. **内存分配策略**：静态分配 vs 动态分配、内存池技术\n"
    analysis += "4. **数据传输优化**：异步传输、pinned memory、统一内存\n"
    return analysis


def _add_communication_analysis(topic: str) -> str:
    """通信相关分析"""
    analysis = "### 通信模式与优化\n\n"
    analysis += "1. **通信开销分析**：延迟 vs 带宽、消息大小影响\n"
    analysis += "2. **模式选择**：点对点 vs 集体通信、阻塞 vs 非阻塞\n"
    analysis += "3. **拓扑感知**：基于硬件拓扑优化通信路径\n"
    analysis += "4. **计算通信重叠**：使用非阻塞通信隐藏通信开销\n"
    return analysis


def _add_parallelism_analysis(topic: str) -> str:
    """并行性相关分析"""
    analysis = "### 并行度与可扩展性\n\n"
    analysis += "1. **并行粒度**：任务级、数据级、指令级并行\n"
    analysis += "2. **可扩展性分析**：强扩展 vs 弱扩展、Amdahl定律\n"
    analysis += "3. **负载均衡策略**：静态划分、动态调度、工作窃取\n"
    analysis += "4. **并行模式选择**：MapReduce、分治、流水线等\n"
    return analysis