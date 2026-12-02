#!/usr/bin/env bash
set -euo pipefail

image='ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04'
name='workbench-llama'
port=8080

if [[ $# -eq 1 && "$1" == 'stop' ]]; then
  docker stop "$name"
  exit
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
  printf 'Usage: bash scripts/serve_jetson.sh MODEL.gguf [PORT]\n' >&2
  exit 2
fi

if [[ $# -eq 2 ]]; then
  port="$2"
fi
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1024 || 10#$port > 65535 )); then
  printf 'Port must be 1024–65535.\n' >&2
  exit 2
fi

model="$(realpath -e -- "$1")"
if [[ ! -f "$model" || "$model" != *.gguf ]]; then
  printf 'A local GGUF file is required.\n' >&2
  exit 2
fi

docker run --rm --name "$name" --runtime=nvidia --network host --pull never \
  --volume "$model:/models/workbench.gguf:ro" \
  "$image" llama-server \
  --model /models/workbench.gguf --alias workbench \
  --jinja --parallel 1 -c 4096 -ngl 99 --host 127.0.0.1 --port "$port"
