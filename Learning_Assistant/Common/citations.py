# Common/citations.py
"""引用溯源格式化（纯逻辑，可单测）。

chunk 元数据约定（pdf_loader 入库时写入）：
- source: 来源文件名，如 book.pdf
- chapter: 所属章节标题
- page: 教材页码（1 起；旧索引无此字段，显示时自动省略）
"""


def citation_label(metadata: dict, index: int) -> str:
    """生成如「【参考片段 1 | 第3章 并行编程模型 | 第 42 页 | book.pdf】」的引用头。"""
    metadata = metadata or {}
    parts = [f"参考片段 {index}"]
    chapter = metadata.get("chapter")
    if chapter:
        parts.append(str(chapter).strip())
    page = metadata.get("page")
    if page:
        parts.append(f"第 {page} 页")
    source = metadata.get("source")
    if source:
        parts.append(str(source))
    return "【" + " | ".join(parts) + "】"


def format_doc_with_citation(doc, index: int, preview_chars: int = None) -> str:
    content = (doc.page_content or "").strip()
    if preview_chars and len(content) > preview_chars:
        content = content[:preview_chars] + "..."
    return f"{citation_label(getattr(doc, 'metadata', {}), index)}\n{content}"


CITATION_INSTRUCTION = (
    "引用规范：回答中用到参考片段的内容时，在句末标注片段编号，如 [1]、[2]，"
    "编号与检索结果中的【参考片段 N】一一对应；不要编造不存在的编号、章节或页码。"
)
