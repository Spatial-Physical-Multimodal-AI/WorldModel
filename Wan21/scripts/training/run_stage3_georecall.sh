#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/Wan21:$ROOT/shared${PYTHONPATH:+:$PYTHONPATH}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_DEBUG=WARN
CONFIG_PATH="${CONFIG_PATH:-Wan21/configs/stage3_georecall.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/stage3/georecall_$(date -u +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-logs/stage3/$(basename "$CHECKPOINT_DIR")}"
RESUME_FROM="${RESUME_FROM:-none}"
extra=()
[[ -z "${STAGE2_CKPT:-}" ]] || extra=(--generator_ckpt "$STAGE2_CKPT")
mkdir -p "$LOG_DIR"
CACHE_ROOT="$(cd "$LOG_DIR"; pwd)/compile_cache"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
exec torchrun --nproc_per_node="${NUM_GPUS_PER_NODE:-8}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29751}" \
  Wan21/stage3_train.py --config_path "$CONFIG_PATH" --logdir "$CHECKPOINT_DIR" \
  --log_dir "$LOG_DIR" --resume_from "$RESUME_FROM" "${extra[@]}" "$@"
