#!/bin/bash

# 基于脚本位置推导项目根（openwebui/ 的上一级），换目录不用改
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
HF_CACHE="$HOME/.cache/huggingface"
PIP_CACHE="$HOME/pip_cache"

mkdir -p "$PIP_CACHE"

docker run -d \
    --name parallel_ai_openwebui \
    --restart always \
    -p 8080:8080 \
    --gpus all \
    -e HF_HOME="/cache/huggingface" \
    -e TRANSFORMERS_CACHE="/cache/huggingface" \
    -e PYTHONPATH="/project" \
    -e PIPELINES_DIR="/app/backend/pipelines" \
    -e OPENAI_API_BASE_URLS="http://host.docker.internal:8000/v1" \
    -e OPENAI_API_KEYS="sk-local" \
    -e ENABLE_OLLAMA_API="false" \
    -e HTTP_PROXY="" \
    -e HTTPS_PROXY="" \
    -e NO_PROXY="" \
    -v "$PROJECT_ROOT:/project" \
    -v "$PROJECT_ROOT:/app/backend/pipelines" \
    -v "$HF_CACHE:/cache/huggingface" \
    -v "$PIP_CACHE:/root/.cache/pip" \
    -v ~/docker_share:/app/backend/data \
    ghcr.io/open-webui/open-webui:cuda

echo "✅ Open WebUI 容器已启动，访问 http://localhost:8080"