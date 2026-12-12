#!/usr/bin/env bash
# Starts a LOCAL LLM server (vLLM, OpenAI-compatible API) on 127.0.0.1:8000 on the GPU server.
# Run it in its own tmux window and leave it running while scripts/40_reasoning.py works:
#   tmux new -s llm      ->  bash scripts/39_start_llm.sh      (detach: Ctrl-B D)
# First run: creates a SEPARATE env (~/vault/Sabzevari/env-llm) so vLLM's own torch/CUDA pins never touch
# the training env, and downloads the open model weights once (~15 GB) into ~/vault/Sabzevari/hf_cache.
# Binds to 127.0.0.1 only. No API key, no patient data leaves the server.
set -euo pipefail
ROOT=~/vault/Sabzevari
ENV=$ROOT/env-llm
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
export HF_HOME=$ROOT/hf_cache
if [[ ! -x "$ENV/bin/vllm" ]]; then
  conda create -y -p "$ENV" python=3.11
  "$ENV/bin/pip" install vllm
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
exec "$ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 8192 \
     --gpu-memory-utilization 0.45 --served-model-name "$MODEL"
