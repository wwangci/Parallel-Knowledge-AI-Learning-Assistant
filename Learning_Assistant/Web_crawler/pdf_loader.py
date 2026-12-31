import os
import sys
import re
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
# 嵌入模型与检索层共用同一配置（EMBED_MODEL_NAME 环境变量）
from Rag_Agent.Rag_Node import get_embeddings
import pdfplumber  # 专为文字版PDF优化的提取库

# ========== 1. 路径配置 ==========
PDF_PATH = project_root / "Parallel_Knowledge/book.pdf"
INDEX_DIR = project_root / "db"
INDEX_DIR.mkdir(parents=True, exist_ok=True)


# ========== 2. 文本清洗与增强函数 ==========
def clean_text_pdf(text: str) -> str:
    """深度清洗文字版PDF的排版噪声"""
    # 1. 去除常见页眉页脚（可根据你的教材实际内容调整正则）
    text = re.sub(r'^并行计算.*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^第\s*\d+\s*页$', '', text, flags=re.MULTILINE)
    # 2. 去除孤立页码行
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # 3. 合并跨页断词（英文连字符）和中文断行
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'([^\.\?!\n])\n(?=[a-zA-Z\u4e00-\u9fa5])', r'\1', text)  # 去掉无语义的换行
    # 4. 压缩多余空行和空格
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()


CHAPTER_PATTERN = re.compile(
    r'((?:第[一二三四五六七八九十百]+章|Chapter\s+\d+|[0-9]+\.[0-9]+(?:\.[0-9]+)?)\s+.*)')


def extract_with_context(pdf_path: Path) -> list[Document]:
    """按页提取 PDF，注入章节上下文，并记录页码元数据（引用溯源用）。

    与 v1 的区别：v1 把全书拼成一整段再切，页码信息丢失；
    现在逐页处理，章节状态跨页延续，每个 Document 带
    metadata={source, chapter, page}，分块后元数据自动继承。
    """
    print(f"正在使用 pdfplumber 精细提取: {pdf_path.name}...")
    documents = []
    current_chapter = "导言"
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            raw = page.extract_text()
            if not raw:
                continue
            text = clean_text_pdf(raw)
            splits = CHAPTER_PATTERN.split(text)
            for part in splits:
                if not part.strip():
                    continue
                if CHAPTER_PATTERN.match(part):
                    current_chapter = part.strip()
                    continue
                enhanced = f"【所属章节: {current_chapter}】\n{part}"
                documents.append(Document(
                    page_content=enhanced,
                    metadata={"source": pdf_path.name,
                              "chapter": current_chapter,
                              "page": i + 1},
                ))
            if (i + 1) % 50 == 0:
                print(f"  - 已提取 {i + 1}/{total_pages} 页...")
    return documents


# ========== 3. 主处理流程 ==========
def build_knowledge_base():
    if not PDF_PATH.exists():
        print(f"找不到 PDF 文件: {PDF_PATH}")
        return
    # 1. 提取并增强
    documents = extract_with_context(PDF_PATH)
    if not documents:
        print("未能提取任何文本，请检查 PDF 是否为纯文字版。")
        return
    print(f"提取完成，共生成 {len(documents)} 个章节文本段，开始精细分块...")
    # 2. 精细分块
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,  # 600字非常适合教材的段落长度
        chunk_overlap=150,  # 150字重叠，确保定义和解释不被生硬切断
        add_start_index=True,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    # 过滤掉过短的无意义分块
    chunks = [c for c in chunks if len(c.page_content.strip()) > 30]
    print(f"最终生成 {len(chunks)} 个高质量文本块")
    # 3. 重建向量库
    print("正在重建向量数据库...")
    # 强制全量重建，确保旧的不准确索引被完全覆盖
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    vectorstore.save_local(str(INDEX_DIR))
    print(f"✅ 知识库构建完成！索引已保存至: {INDEX_DIR}")
    print(f"共入库 {len(chunks)} 个文本块。")


if __name__ == "__main__":
    build_knowledge_base()