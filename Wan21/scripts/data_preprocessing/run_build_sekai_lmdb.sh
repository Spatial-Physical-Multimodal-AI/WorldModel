#!/bin/bash
# Build the sekai-game-walking SFT LMDB for Wan + PRoPE training.
# Reads raw .mp4 + .npz camera params directly from the extracted folder.
#
# Usage:
#   bash Wan21/scripts/data_preprocessing/run_build_sekai_lmdb.sh
# Env overrides (optional):
#   NUM_GPUS      number of GPUs (default 8)
#   MAX_VIDEOS    limit videos for a smoke test (default 0 = all)
#   AUTO_GPU      1 = auto-select the freest GPUs (default 0 = use cuda:0..N-1)
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"

SEKAI_DIR=${SEKAI_DIR:-"/home/lmy/lmy/datasets/sekai-game-walking/extracted/sekai-game-walking"}
SEKAI_CSV=${SEKAI_CSV:-"/home/lmy/lmy/datasets/sekai-game-walking/train/sekai-game-walking.csv"}
OUTPUT_DIR=${OUTPUT_DIR:-"./dataset/SekaiGameWalking"}
VAE_PATH=${VAE_PATH:-"Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"}
NUM_GPUS=${NUM_GPUS:-8}
MAX_VIDEOS=${MAX_VIDEOS:-0}
CLIPS_PER_VIDEO=${CLIPS_PER_VIDEO:-1}
CLIP_STRIDE=${CLIP_STRIDE:-0}
# Number of encoding processes sharing EACH GPU (e.g. 2 = 2 procs per GPU).
# Total launched processes = NUM_GPUS * PROCS_PER_GPU.
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
TOTAL_PROC=$((NUM_GPUS * PROCS_PER_GPU))

# Auto-select the NUM_GPUS freest physical GPUs via CUDA_VISIBLE_DEVICES.
# Off by default (AUTO_GPU=0). Set AUTO_GPU=1 to pick GPUs by lowest memory
# usage (utilization as tiebreaker) instead of always using cuda:0..NUM_GPUS-1.
AUTO_GPU=${AUTO_GPU:-0}
if [ "$AUTO_GPU" = "1" ]; then
  SELECTED_GPUS=$(python Wan21/scripts/utils/select_free_gpus.py --num "$NUM_GPUS")
  export CUDA_VISIBLE_DEVICES="$SELECTED_GPUS"
  echo "  AUTO_GPU: selected freest GPUs -> CUDA_VISIBLE_DEVICES=$SELECTED_GPUS"
fi

echo "=== Build sekai-game-walking LMDB ==="
echo "  SEKAI_DIR       : $SEKAI_DIR"
echo "  OUTPUT_DIR      : $OUTPUT_DIR"
echo "  NUM_GPUS        : $NUM_GPUS  MAX_VIDEOS: $MAX_VIDEOS"
echo "  CLIPS_PER_VIDEO : $CLIPS_PER_VIDEO  CLIP_STRIDE: $CLIP_STRIDE"
echo "  PROCS_PER_GPU   : $PROCS_PER_GPU  TOTAL_PROC: $TOTAL_PROC"

MAX_VIDEOS_ARG=""
if [ "$MAX_VIDEOS" -gt 0 ]; then
  MAX_VIDEOS_ARG="--max_videos $MAX_VIDEOS"
fi

# Extra args: env-var driven + any CLI args passed through (e.g. --clips_per_video 12)
EXTRA_ARGS=""
if [ "$CLIPS_PER_VIDEO" -gt 1 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --clips_per_video $CLIPS_PER_VIDEO"
fi
if [ "$CLIP_STRIDE" -gt 0 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --clip_stride $CLIP_STRIDE"
fi
if [ "$PROCS_PER_GPU" -gt 1 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --procs_per_gpu $PROCS_PER_GPU"
fi

if [ "$TOTAL_PROC" -gt 1 ]; then
  torchrun --nproc_per_node=$TOTAL_PROC \
    Wan21/scripts/data_preprocessing/build_sekai_lmdb.py \
    --data_dir "$SEKAI_DIR" \
    --csv_path "$SEKAI_CSV" \
    --output_dir "$OUTPUT_DIR" \
    --vae_path "$VAE_PATH" \
    $MAX_VIDEOS_ARG \
    $EXTRA_ARGS "$@"
else
  python Wan21/scripts/data_preprocessing/build_sekai_lmdb.py \
    --data_dir "$SEKAI_DIR" \
    --csv_path "$SEKAI_CSV" \
    --output_dir "$OUTPUT_DIR" \
    --vae_path "$VAE_PATH" \
    $MAX_VIDEOS_ARG \
    $EXTRA_ARGS "$@"
fi

echo "=== Done: LMDB at $OUTPUT_DIR/data ==="
