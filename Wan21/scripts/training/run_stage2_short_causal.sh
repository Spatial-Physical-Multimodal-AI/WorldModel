#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/Wan21:$ROOT/shared${PYTHONPATH:+:$PYTHONPATH}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_DEBUG=WARN
CONFIG_PATH="${CONFIG_PATH:-Wan21/configs/stage2_short_causal.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/stage2/short_$(date -u +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-logs/stage2/$(basename "$CHECKPOINT_DIR")}"
RESUME_FROM="${RESUME_FROM:-none}"
extra=()
[[ -z "${STAGE1_CKPT:-}" ]] || extra=(--generator_ckpt "$STAGE1_CKPT")
mkdir -p "$LOG_DIR"
exec torchrun --nproc_per_node="${NUM_GPUS_PER_NODE:-8}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29741}" \
  Wan21/stage2_train.py --config_path "$CONFIG_PATH" --logdir "$CHECKPOINT_DIR" \
  --log_dir "$LOG_DIR" --resume_from "$RESUME_FROM" "${extra[@]}" "$@"
