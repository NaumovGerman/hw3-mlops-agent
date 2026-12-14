#!/usr/bin/env bash
# Apple Silicon, llama.cpp b13171. The two servers run outside Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .models
cd .models

running() {
    [[ -s $1.pid ]] && ps -p "$(cat "$1.pid")" -o command= | grep -q "llama-server .*--alias $1 "
}

if [[ ${1:-} == down ]]; then
    for name in qwen3 bge-m3; do
        if running "$name"; then kill "$(cat "$name.pid")"; fi
    done
    exit 0
fi
[[ ${1:-} == up ]] || { echo "Usage: bash tools/local_models.sh up|down"; exit 2; }

fetch() {
    local file=$1 sha=$2 url=$3
    if [[ ! -f $file ]]; then
        curl -fLSs --retry 3 -C - "$url" -o "$file.part"
        echo "$sha  $file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    else
        echo "$sha  $file" | shasum -a 256 -c -
    fi
}

fetch llama.tar.gz 2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b \
    https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-macos-arm64.tar.gz
if [[ ! -x llama-b13171/llama-server ]]; then tar xzf llama.tar.gz; fi
fetch qwen.gguf 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597 \
    https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
fetch bge.gguf 6d39681b26c61279ac1f82db35a04a05009e94c415b51c858ff571489a82fc06 \
    https://huggingface.co/gpustack/bge-m3-GGUF/resolve/2d48f1737679ad900d5c26c5aad5410e9c70fdca/bge-m3-Q4_K_M.gguf

start() {
    local name=$1 port=$2
    shift 2
    if ! running "$name"; then
        nohup ./llama-b13171/llama-server --host 127.0.0.1 --port "$port" --alias "$name" \
            -np 1 -t 2 -tb 2 -ngl 99 "$@" > "$name.log" 2>&1 < /dev/null &
        echo $! > "$name.pid"
    fi
    for ((i=0; i<90; i++)); do
        sleep 1
        running "$name" || break
        if curl -fs --max-time 2 "http://127.0.0.1:$port/health"; then echo " $name"; return; fi
    done
    tail -20 "$name.log"
    exit 1
}
start qwen3 8140 -m qwen.gguf -c 8192
start bge-m3 8141 -m bge.gguf -c 2048 -b 2048 -ub 2048 --embedding --pooling cls
