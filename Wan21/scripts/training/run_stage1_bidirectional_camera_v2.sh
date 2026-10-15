#!/bin/bash
# Stage 1: Bidirectional SFT with camera (PRoPE) on the combined V2 LMDB
# (sekai-game-walking + DL3DV).
set -e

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
TOTAL_GPUS=$((NUM_GPUS_PER_NODE * NNODES))
CHECKPOINT_DIR=${CHECKPOINT_DIR:-"checkpoints/stage1"}
LOG_DIR=${LOG_DIR:-"logs/stage1"}
mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"

# Auto-select the NUM_GPUS_PER_NODE freest physical GPUs via CUDA_VISIBLE_DEVICES.
# Off by default (AUTO_GPU=0). Set AUTO_GPU=1 to pick GPUs by lowest memory
# usage (utilization as tiebreaker) instead of always using cuda:0..N-1.
AUTO_GPU=${AUTO_GPU:-0}
if [ "$AUTO_GPU" = "1" ]; then
  SELECTED_GPUS=$(python Wan21/scripts/utils/select_free_gpus.py --num "$NUM_GPUS_PER_NODE")
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPUS"
  echo "  AUTO_GPU: selected freest GPUs -> CUDA_VISIBLE_DEVICES=$SELECTED_GPUS"
fi

echo "=== Stage 1 (v2): Bidirectional Camera Control ==="
echo "  NNODES: $NNODES, NODE_RANK: $NODE_RANK, TOTAL_GPUS: $TOTAL_GPUS"

torchrun \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  --nproc_per_node=$NUM_GPUS_PER_NODE \
  --nnodes=$NNODES \
  --node_rank=$NODE_RANK \
  Wan21/wan_train.py \
  --config_path Wan21/configs/bidirectional_camera_v2.yaml \
  --logdir "$CHECKPOINT_DIR" \
  --wandb-save-dir "$LOG_DIR" \
  --sp_size 1
