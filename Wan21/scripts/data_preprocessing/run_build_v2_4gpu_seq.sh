#!/bin/bash
# Build the V2 combined LMDB sequentially on 4 GPUs:
#   1) sekai-game-walking  (4 GPUs)  -> ./dataset/sekai/data
#   2) DL3DV-10K           (4 GPUs)  -> ./dataset/DL3DV/data
#   3) merge sekai + DL3DV           -> ./dataset/V2/data
#
# Each dataset is processed one after the other (not in parallel), so only 4
# GPUs are needed at any moment. The original sekai-only LMDB at
# ./dataset/SekaiGameWalking is left untouched (V2 sekai goes to ./dataset/sekai).
#
# Usage:
#   bash Wan21/scripts/data_preprocessing/run_build_v2_4gpu_seq.sh
#
# Env overrides:
#   NUM_GPUS       GPUs used per dataset (default 4)
#   AUTO_GPU       1 = auto-select the NUM_GPUS freest GPUs (default 0)
#   MAX_VIDEOS     limit sekai videos for a smoke test (default 0 = all)
#   MAX_SCENES     limit DL3DV scenes for a smoke test (default 0 = all)
#   CLIPS_PER_VIDEO / CLIPS_PER_SCENE / CLIP_STRIDE  passed through to builders
#   SEKAI_DATA     sekai LMDB data dir (default ./dataset/sekai/data)
#   DL3DV_DATA     dl3dv LMDB data dir (default ./dataset/DL3DV/data)
#   V2_DATA        combined LMDB dir (default ./dataset/V2/data)
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"

NUM_GPUS=${NUM_GPUS:-4}
AUTO_GPU=${AUTO_GPU:-0}

SEKAI_DATA=${SEKAI_DATA:-"./dataset/sekai/data"}
DL3DV_DATA=${DL3DV_DATA:-"./dataset/DL3DV/data"}
V2_DATA=${V2_DATA:-"./dataset/V2/data"}

# Pass-through overrides (empty = use each builder's own defaults).
MAX_VIDEOS=${MAX_VIDEOS:-0}
MAX_SCENES=${MAX_SCENES:-0}
CLIPS_PER_VIDEO=${CLIPS_PER_VIDEO:-1}
CLIPS_PER_SCENE=${CLIPS_PER_SCENE:-1}
CLIP_STRIDE=${CLIP_STRIDE:-0}

echo "=== Build V2 combined LMDB (sequential, $NUM_GPUS GPUs) ==="
echo "  NUM_GPUS    : $NUM_GPUS  AUTO_GPU: $AUTO_GPU"
echo "  SEKAI_DATA  : $SEKAI_DATA"
echo "  DL3DV_DATA  : $DL3DV_DATA"
echo "  V2_DATA     : $V2_DATA"

# ---------------------------------------------------------------------------
# 1) sekai-game-walking
# ---------------------------------------------------------------------------
echo ">>> [1/3] Building sekai LMDB -> $(dirname "$SEKAI_DATA") ..."
NUM_GPUS="$NUM_GPUS" AUTO_GPU="$AUTO_GPU" \
  MAX_VIDEOS="$MAX_VIDEOS" \
  CLIPS_PER_VIDEO="$CLIPS_PER_VIDEO" CLIP_STRIDE="$CLIP_STRIDE" \
  OUTPUT_DIR="$(dirname "$SEKAI_DATA")" \
  bash Wan21/scripts/data_preprocessing/run_build_sekai_lmdb.sh

# ---------------------------------------------------------------------------
# 2) DL3DV-10K
# ---------------------------------------------------------------------------
echo ">>> [2/3] Building DL3DV LMDB -> $(dirname "$DL3DV_DATA") ..."
NUM_GPUS="$NUM_GPUS" AUTO_GPU="$AUTO_GPU" \
  MAX_SCENES="$MAX_SCENES" \
  CLIPS_PER_SCENE="$CLIPS_PER_SCENE" CLIP_STRIDE="$CLIP_STRIDE" \
  OUTPUT_DIR="$(dirname "$DL3DV_DATA")" \
  bash Wan21/scripts/data_preprocessing/run_build_dl3dv_lmdb.sh

# ---------------------------------------------------------------------------
# 3) merge
# ---------------------------------------------------------------------------
for d in "$SEKAI_DATA" "$DL3DV_DATA"; do
  if [ ! -f "$d/data.mdb" ]; then
    echo "ERROR: missing LMDB at $d" >&2
    exit 1
  fi
done

echo ">>> [3/3] Merging $SEKAI_DATA + $DL3DV_DATA -> $V2_DATA ..."
python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
  --src "$SEKAI_DATA" \
  --src "$DL3DV_DATA" \
  --dst "$V2_DATA" \
  --overwrite

echo "=== Done: combined LMDB at $V2_DATA ==="
