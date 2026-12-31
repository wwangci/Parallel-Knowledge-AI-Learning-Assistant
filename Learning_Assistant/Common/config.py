"""统一配置：全部从环境变量读取，仓库内不含任何真实密钥。

本地使用：复制项目根目录 .env.example 为 .env 并填入自己的值；
或直接 export 对应环境变量。python-dotenv 会自动加载 .env（若存在）。
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    # 项目根目录（Learning_Assistant/Common/ 的上两级）
    _ROOT = Path(__file__).resolve().parents[2]
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass


def _get(*names, default=""):
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


# LLM 接口（OpenAI 兼容）。LLM_* 优先，兼容标准 OPENAI_* 命名。
LLM_API_KEY = _get("LLM_API_KEY", "OPENAI_API_KEY")
LLM_BASE_URL = _get("LLM_BASE_URL", "OPENAI_BASE_URL",
                    default="https://api.openai.com/v1")
LLM_MODEL = _get("LLM_MODEL", "OPENAI_MODEL", default="gpt-4o-mini")

# 路由/裁判等轻量任务可用更便宜的模型，未设置时回退主模型。
LLM_ROUTER_MODEL = _get("LLM_ROUTER_MODEL", default=LLM_MODEL)
# 知识图谱结构化抽取模型，未设置时回退主模型。
LLM_CHART_MODEL = _get("LLM_CHART_MODEL", default=LLM_MODEL)

LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", default="0.7"))
LLM_ROUTER_TEMPERATURE = float(_get("LLM_ROUTER_TEMPERATURE", default="0"))

# 检索模型（与索引必须一致，见 start.sh / rebuild_index.py）
EMBED_MODEL_NAME = _get("EMBED_MODEL_NAME", default="BAAI/bge-m3")
RERANKER_MODEL_NAME = _get("RERANKER_MODEL_NAME",
                           default="BAAI/bge-reranker-v2-m3")
