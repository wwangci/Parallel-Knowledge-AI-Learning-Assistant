#!/usr/bin/env bash
# 并行计算学习助手后端启动脚本
# 索引已用 bge-m3 重建，embedding 模型必须与索引一致，否则检索维度报错。
set -e
cd "$(dirname "$0")"
export EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-BAAI/bge-m3}"
export RERANKER_MODEL_NAME="${RERANKER_MODEL_NAME:-BAAI/bge-reranker-v2-m3}"
# HuggingFace 镜像（模型已缓存时不影响；换机器首次下载更稳）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
echo "启动后端: EMBED_MODEL_NAME=$EMBED_MODEL_NAME RERANKER_MODEL_NAME=$RERANKER_MODEL_NAME"
exec python fastapi_server.py
