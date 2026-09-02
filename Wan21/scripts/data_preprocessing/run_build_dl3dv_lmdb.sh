#!/bin/bash
# Build the DL3DV-10K SFT LMDB for Wan + PRoPE training.
# Reads raw PNG frames (images_8/) + transforms.json directly from DL3DV scenes.
#
# Usage:
#   bash Wan21/scripts/data_preprocessing/run_build_dl3dv_lmdb.sh
# Env overrides (optional):
#   DL3DV_DIR     DL3DV root (default /home/lmy/lmy/datasets/DL3DV)
#   OUTPUT_DIR    output root (default ./dataset/DL3DV)
#   VAE_PATH      Wan VAE checkpoint
#   NUM_GPUS      number of GPUs (default 8)
#   MAX_SCENES    limit scenes for a smoke test (default 0 = all)
#   AUTO_GPU      1 = auto-select the freest GPUs (default 0 = use cuda:0..N-1)
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"

DL3DV_DIR=${DL3DV_DIR:-"/home/lmy/lmy/datasets/DL3DV"}
OUTPUT_DIR=${OUTPUT_DIR:-"./dataset/DL3DV"}
VAE_PATH=${VAE_PATH:-"Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"}
NUM_GPUS=${NUM_GPUS:-8}
MAX_SCENES=${MAX_SCENES:-0}
CLIPS_PER_SCENE=${CLIPS_PER_SCENE:-1}
CLIP_STRIDE=${CLIP_STRIDE:-0}
CAPTION=${CAPTION:-""}
# Number of encoding processes sharing EACH GPU (e.g. 2 = 2 procs per GPU).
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

echo "=== Build DL3DV LMDB ==="
echo "  DL3DV_DIR       : $DL3DV_DIR"
echo "  OUTPUT_DIR      : $OUTPUT_DIR"
echo "  NUM_GPUS        : $NUM_GPUS  MAX_SCENES: $MAX_SCENES"
echo "  CLIPS_PER_SCENE : $CLIPS_PER_SCENE  CLIP_STRIDE: $CLIP_STRIDE"
echo "  PROCS_PER_GPU   : $PROCS_PER_GPU  TOTAL_PROC: $TOTAL_PROC"

MAX_SCENES_ARG=""
if [ "$MAX_SCENES" -gt 0 ]; then
  MAX_SCENES_ARG="--max_scenes $MAX_SCENES"
fi

CAPTION_ARG=""
if [ -n "$CAPTION" ]; then
  CAPTION_ARG="--caption $CAPTION"
fi

# Extra args: env-var driven + any CLI args passed through
EXTRA_ARGS=""
if [ "$CLIPS_PER_SCENE" -gt 1 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --clips_per_scene $CLIPS_PER_SCENE"
fi
if [ "$CLIP_STRIDE" -gt 0 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --clip_stride $CLIP_STRIDE"
fi
if [ "$PROCS_PER_GPU" -gt 1 ]; then
  EXTRA_ARGS="$EXTRA_ARGS --procs_per_gpu $PROCS_PER_GPU"
fi

if [ "$TOTAL_PROC" -gt 1 ]; then
  torchrun --nproc_per_node=$TOTAL_PROC \
    Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py \
    --data_dir "$DL3DV_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --vae_path "$VAE_PATH" \
    $MAX_SCENES_ARG \
    $CAPTION_ARG \
    $EXTRA_ARGS "$@"
else
  python Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py \
    --data_dir "$DL3DV_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --vae_path "$VAE_PATH" \
    $MAX_SCENES_ARG \
    $CAPTION_ARG \
    $EXTRA_ARGS "$@"
fi

echo "=== Done: LMDB at $OUTPUT_DIR/data ==="
