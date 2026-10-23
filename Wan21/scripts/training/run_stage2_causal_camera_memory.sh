#!/bin/bash
# Stage 2: complementary memory and detached autoregressive rehearsal.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export NCCL_DEBUG=WARN

NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-29600}
if [ "$NNODES" = "1" ]; then
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
fi
CONFIG_PATH=${CONFIG_PATH:-Wan21/configs/causal_camera_memory.yaml}
RESUME_FROM=${RESUME_FROM:-none}
checkpoint_args=()
[[ -z "${STAGE1_CKPT:-}" ]] || checkpoint_args=(--generator_ckpt "$STAGE1_CKPT")
TOTAL_GPUS=$((NUM_GPUS_PER_NODE * NNODES))
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"checkpoints/stage2/$(date -u +%Y%m%d_%H%M%S)_$$"}
LOG_DIR=${LOG_DIR:-"logs/stage2"}
if [[ "$RESUME_FROM" != none ]]; then
  RESUME_FROM=$(python Wan21/wan_utils/training_resume.py --resolve "$RESUME_FROM")
  CHECKPOINT_DIR="$(dirname "$RESUME_FROM")"
fi
mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"

AUTO_GPU=${AUTO_GPU:-0}
if [ "$AUTO_GPU" = "1" ]; then
  SELECTED_GPUS=$(python Wan21/scripts/utils/select_free_gpus.py --num "$NUM_GPUS_PER_NODE")
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPUS"
  echo "  AUTO_GPU: selected freest GPUs -> CUDA_VISIBLE_DEVICES=$SELECTED_GPUS"
fi

echo "=== Stage 2: Complementary Camera Memory ==="
echo "  NNODES: $NNODES, NODE_RANK: $NODE_RANK, TOTAL_GPUS: $TOTAL_GPUS"
echo "  Full training state: RESUME_FROM=$RESUME_FROM; output=$CHECKPOINT_DIR"

torchrun \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  --nproc_per_node=$NUM_GPUS_PER_NODE \
  --nnodes=$NNODES \
  --node_rank=$NODE_RANK \
  Wan21/wan_train.py \
  --config_path "$CONFIG_PATH" \
  "${checkpoint_args[@]}" \
  --logdir "$CHECKPOINT_DIR" \
  --wandb-save-dir "$LOG_DIR" \
  --resume_from "$RESUME_FROM" \
  --sp_size 1 "$@"
