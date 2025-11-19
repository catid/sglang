#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LD_LIBRARY_PATH="$ROOT/.venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM:-0}
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=${MAX_JOBS:-16}
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-16}
export UV_COMPILE_PARALLEL=${UV_COMPILE_PARALLEL:-16}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
PORT=${PORT:-30000}

exec "$ROOT/.venv/bin/python" -m sglang.launch_server \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct-FP8 \
  --tp 4 \
  --attention-backend triton \
  --mem-fraction-static 0.7 \
  --cuda-graph-max-bs 16 \
  --disable-cuda-graph \
  --host 0.0.0.0 \
  --port "$PORT" \
  "$@"
