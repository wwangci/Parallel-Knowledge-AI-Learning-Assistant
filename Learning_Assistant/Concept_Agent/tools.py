import time
from typing import List
from langchain.tools import tool
from langchain_core.documents import Document
from Rag_Agent.Rag_Node import rag_search
from Common.citations import format_doc_with_citation


def format_retrieved_documents(documents: List[Document]) -> str:
    if not documents:
        return "未在本地知识库检索到直接相关的内容，将基于模型知识回答。"
    formatted_parts = [
        format_doc_with_citation(doc, i + 1)
        for i, doc in enumerate(documents[:3])
    ]
    separator = "\n" + "─" * 50 + "\n"
    return f"检索结果：\n{separator}{separator.join(formatted_parts)}{separator}"


@tool
def retrieve_concept(query: str) -> str:
    """信息检索工具：检索与查询最相关的知识片段，供综合分析与概念解释使用。"""
    start_time = time.time()
    try:
        # 恢复直接同步调用，确保 Agent 能正确拿到结果
        docs = rag_search(query, top_k=5)
        if not docs:
            return "未在本地知识库检索到直接相关的内容，将基于模型知识回答。"
        formatted = format_retrieved_documents(docs)
        print(f"信息检索完成，文档数: {len(docs)}，耗时: {time.time() - start_time:.2f}秒")
        return formatted
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"检索出现错误：{type(e).__name__}: {e!r}")
        return f"检索出现错误：{e}，将基于已有知识回答。"