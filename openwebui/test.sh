docker run \
    -d \
    -e HTTP_PROXY="http://127.0.0.1:12065" \
    -e HTTPS_PROXY="http://127.0.0.1:12065" \
    -e NO_PROXY="127.0.0.1,localhost,192.168.*" \
    --network host \
    --gpus all \
    -v ~/docker_share:/app/backend/data \
    --name barton_openwebui \
    --restart always \
    ghcr.io/open-webui/open-webui:cuda   