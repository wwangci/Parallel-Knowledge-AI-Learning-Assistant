import time
from typing import Optional
from langchain.tools import tool
from Rag_Agent.Rag_Node import rag_search
from Common.citations import citation_label


@tool
def search_learning_resources(
        topic: str,
        level: Optional[str] = None,
        duration: Optional[str] = None
) -> str:
    """
    从知识库检索特定技术主题的学习路线、教程和指南资料。
    当用户需要学习路线、入门指导、进阶规划或推荐资源时调用此工具。
    参数:
        topic: 学习主题，如"CUDA"、"MPI并行计算"、"GPU内存优化"
        level: 可选，用户当前水平，如"beginner"(初学者)、"intermediate"(中级)、"advanced"(高级)
        duration: 可选，用户期望的学习周期，如"1个月"、"3个月"
    返回:
        检索到的学习路线和教程资料，供大模型规划个性化学习路径。
    """
    start_time = time.time()
    try:
        # 1. 构建面向学习规划的查询词
        level_map = {
            "beginner": "入门 基础 初学者",
            "intermediate": "进阶 中级 提高",
            "advanced": "高级 深入 专家"
        }
        level_desc = level_map.get(level, "") if level else ""
        query_parts = [topic, level_desc, "学习路径 教程 指南 实践路线"]
        if duration:
            query_parts.append(duration)
        search_query = " ".join(query_parts)
        # 2. 检索知识库
        docs = rag_search(search_query, top_k=4)
        # 3. 格式化输出，绝不对内容做行级过滤，保留完整语境
        output = f"# 学习资源检索结果\n\n**主题**：{topic}\n"
        if level:
            output += f"**水平**：{level}\n"
        if duration:
            output += f"**预期时长**：{duration}\n"
        output += "\n"
        if not docs:
            output += "知识库中未检索到现成的学习路线资料。请大模型根据用户提供的主题、水平和时长，结合自身知识为其规划合理的个性化学习路径。\n"
        else:
            output += "请结合以下检索到的资料，为用户规划或整理个性化的学习路径：\n\n"
            for i, doc in enumerate(docs, 1):
                content = doc.page_content.strip()
                # 学习路径需要更完整的上下文，保留800字符
                preview = content[:800] + "..." if len(content) > 800 else content
                output += f"## {citation_label(doc.metadata, i)}\n\n{preview}\n\n"
        end_time = time.time()
        print(f"学习资源检索完成，耗时: {end_time - start_time:.2f}秒")
        return output
    except Exception as e:
        end_time = time.time()
        print(f"学习资源检索失败，耗时: {end_time - start_time:.2f}秒，错误: {e}")
        return f"检索学习资源时出错：{str(e)}"