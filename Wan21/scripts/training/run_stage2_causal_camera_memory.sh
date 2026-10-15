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
CONFIG_PATH=${CONFIG_PATH:-Wan21/configs/causal_camera_memory.yaml}
checkpoint_args=()
[[ -z "${STAGE1_CKPT:-}" ]] || checkpoint_args=(--generator_ckpt "$STAGE1_CKPT")
TOTAL_GPUS=$((NUM_GPUS_PER_NODE * NNODES))
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"checkpoints/stage2"}
LOG_DIR=${LOG_DIR:-"logs/stage2"}
mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"

AUTO_GPU=${AUTO_GPU:-0}
if [ "$AUTO_GPU" = "1" ]; then
  SELECTED_GPUS=$(python Wan21/scripts/utils/select_free_gpus.py --num "$NUM_GPUS_PER_NODE")
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPUS"
  echo "  AUTO_GPU: selected freest GPUs -> CUDA_VISIBLE_DEVICES=$SELECTED_GPUS"
fi

echo "=== Stage 2: Complementary Camera Memory ==="
echo "  NNODES: $NNODES, NODE_RANK: $NODE_RANK, TOTAL_GPUS: $TOTAL_GPUS"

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
  --sp_size 1 "$@"
