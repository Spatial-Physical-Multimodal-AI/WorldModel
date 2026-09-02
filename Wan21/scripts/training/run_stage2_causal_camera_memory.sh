#!/bin/bash
# Stage 2: Causal long-horizon world model with FOV + temporal dual-recall memory
# (HY-WorldPlay-style) on the long-trajectory LMDB (sekai 240-latent + DL3DV scenes).
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export WANDB_MODE=offline
export NCCL_DEBUG=WARN

NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-29600}
TOTAL_GPUS=$((NUM_GPUS_PER_NODE * NNODES))

AUTO_GPU=${AUTO_GPU:-0}
if [ "$AUTO_GPU" = "1" ]; then
  SELECTED_GPUS=$(python Wan21/scripts/utils/select_free_gpus.py --num "$NUM_GPUS_PER_NODE")
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPUS"
  echo "  AUTO_GPU: selected freest GPUs -> CUDA_VISIBLE_DEVICES=$SELECTED_GPUS"
fi

echo "=== Stage 2: Causal Camera Memory (WorldPlay FOV+time recall) ==="
echo "  NNODES: $NNODES, NODE_RANK: $NODE_RANK, TOTAL_GPUS: $TOTAL_GPUS"

torchrun \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  --nproc_per_node=$NUM_GPUS_PER_NODE \
  --nnodes=$NNODES \
  --node_rank=$NODE_RANK \
  Wan21/wan_train.py \
  --config_path Wan21/configs/causal_camera_memory.yaml \
  --logdir logs/causal_camera_memory \
  --sp_size 1
