# Learning_Assistant/rebuild_index.py
"""重建教材向量索引（换嵌入模型 / 补页码元数据时用）。

用法（在 Learning_Assistant 目录下）：
    # 默认模型重建（同时给 chunk 补上页码元数据）
    python rebuild_index.py
    # 切换到 bge-m3（首次运行会下载约 2GB 权重，需联网）
    set EMBED_MODEL_NAME=BAAI/bge-m3        # Windows cmd
    $env:EMBED_MODEL_NAME="BAAI/bge-m3"     # PowerShell
    python rebuild_index.py
    # 只看将要做什么，不真正写索引
    python rebuild_index.py --dry-run

注意：
- 换嵌入模型后维度变化，旧索引与新模型不兼容，必须重建后
  再以相同 EMBED_MODEL_NAME 启动 fastapi_server，否则检索会报错/乱序。
- 重建前会把旧索引目录改名备份为 db_backup_<时间戳>，确认无误后可删。
- 重排模型 RERANKER_MODEL_NAME=BAAI/bge-reranker-v2-m3 无需重建索引，
  启动时设置环境变量即可。
"""
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RAG_PRELOAD", "0")  # 别在 import 时就加载旧索引

from Web_crawler.pdf_loader import PDF_PATH, INDEX_DIR, extract_with_context  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402


def main(dry_run: bool = False):
    from Rag_Agent.Rag_Node import EMBED_MODEL, get_embeddings

    print(f"PDF: {PDF_PATH}")
    print(f"索引目录: {INDEX_DIR}")
    print(f"嵌入模型: {EMBED_MODEL}")
    if not PDF_PATH.exists():
        print("找不到教材 PDF，终止。")
        return 1
    documents = extract_with_context(PDF_PATH)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=150, add_start_index=True,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""])
    chunks = [c for c in splitter.split_documents(documents)
              if len(c.page_content.strip()) > 30]
    with_page = sum(1 for c in chunks if c.metadata.get("page"))
    print(f"章节段 {len(documents)} 个，chunk {len(chunks)} 个，"
          f"带页码元数据 {with_page} 个")
    if dry_run:
        print("--dry-run：不写索引。")
        return 0
    if INDEX_DIR.exists():
        backup = INDEX_DIR.with_name(
            f"db_backup_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.move(str(INDEX_DIR), str(backup))
        print(f"旧索引已备份到 {backup}")
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"✅ 索引重建完成，共 {len(chunks)} 个 chunk，模型 {EMBED_MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(dry_run="--dry-run" in sys.argv))
