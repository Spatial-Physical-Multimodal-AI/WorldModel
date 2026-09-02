#!/bin/bash
# Build the combined V2 training LMDB (sekai-game-walking + DL3DV).
#
# This is the master entry point for the V2 camera pipeline. By default it
# MERGES the two already-built LMDBs into ./dataset/V2/data. Set BUILD_SEKAI=1
# and/or BUILD_DL3DV=1 to (re)build a dataset from raw files first.
#
# Usage:
#   # just merge the two pre-built LMDBs (fast, no GPU)
#   bash Wan21/scripts/data_preprocessing/run_build_v2_lmdb.sh
#
#   # rebuild sekai + dl3dv then merge
#   BUILD_SEKAI=1 BUILD_DL3DV=1 bash Wan21/scripts/data_preprocessing/run_build_v2_lmdb.sh
#
# Env overrides:
#   SEKAI_DATA   sekai LMDB dir (default ./dataset/sekai/data)
#   DL3DV_DATA   dl3dv LMDB dir (default ./dataset/DL3DV/data)
#   V2_DATA      combined LMDB dir (default ./dataset/V2/data)
set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PWD/Wan21:$PWD/shared:$PYTHONPATH"

# V2 builds sekai into ./dataset/sekai (NOT ./dataset/SekaiGameWalking), so the
# original sekai-only LMDB is left untouched. SEKAI_DATA points at its data dir.
SEKAI_DATA=${SEKAI_DATA:-"./dataset/sekai/data"}
DL3DV_DATA=${DL3DV_DATA:-"./dataset/DL3DV/data"}
V2_DATA=${V2_DATA:-"./dataset/V2/data"}

BUILD_SEKAI=${BUILD_SEKAI:-0}
BUILD_DL3DV=${BUILD_DL3DV:-0}

echo "=== Build V2 combined LMDB (sekai + DL3DV) ==="
echo "  SEKAI_DATA : $SEKAI_DATA"
echo "  DL3DV_DATA : $DL3DV_DATA"
echo "  V2_DATA    : $V2_DATA"

if [ "$BUILD_SEKAI" = "1" ]; then
  echo ">>> Building sekai LMDB -> $(dirname "$SEKAI_DATA") ..."
  OUTPUT_DIR="$(dirname "$SEKAI_DATA")" \
    bash Wan21/scripts/data_preprocessing/run_build_sekai_lmdb.sh
fi

if [ "$BUILD_DL3DV" = "1" ]; then
  echo ">>> Building DL3DV LMDB ..."
  bash Wan21/scripts/data_preprocessing/run_build_dl3dv_lmdb.sh
fi

for d in "$SEKAI_DATA" "$DL3DV_DATA"; do
  if [ ! -f "$d/data.mdb" ]; then
    echo "ERROR: missing LMDB at $d (build it first, or set BUILD_*=1)" >&2
    exit 1
  fi
done

echo ">>> Merging $SEKAI_DATA + $DL3DV_DATA -> $V2_DATA ..."
python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
  --src "$SEKAI_DATA" \
  --src "$DL3DV_DATA" \
  --dst "$V2_DATA" \
  --overwrite

echo "=== Done: combined LMDB at $V2_DATA ==="
