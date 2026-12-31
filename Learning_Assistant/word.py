from langchain_community.vectorstores import FAISS
from Rag_Agent.Rag_Node import get_embeddings

from pathlib import Path
VECTOR_DB_DIR = str(Path(__file__).resolve().parent / "db")
vectorstore = FAISS.load_local(
    VECTOR_DB_DIR,  # 你的索引目录路径
    get_embeddings(),
    allow_dangerous_deserialization=True
)

# 获取索引中的向量总数（等于文本块数量）
print(f"文本块数量: {vectorstore.index.ntotal}")