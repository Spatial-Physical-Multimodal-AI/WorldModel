#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"

NUM_GPUS=${NUM_GPUS:-8}
OUTPUT_ROOT=${OUTPUT_ROOT:-data/processed/stage1}
SEKAI_DIR=${SEKAI_DIR:-data/raw/Sekai/extracted/sekai-game-walking}
SEKAI_CSV=${SEKAI_CSV:-}
DL3DV_DIR=${DL3DV_DIR:-data/raw/DL3DV}
VAE_PATH=${VAE_PATH:-checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}
BUILD_DATA=${BUILD_DATA:-1}
OVERWRITE=${OVERWRITE:-0}
EXTRACT_SEKAI=${EXTRACT_SEKAI:-0}
read -r -a datasets <<< "${DATASETS:-sekai dl3dv}"
[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPUS must be positive" >&2; exit 2; }
[[ "$BUILD_DATA" =~ ^[01]$ && "$OVERWRITE" =~ ^[01]$ ]] || { echo "BUILD_DATA/OVERWRITE must be 0 or 1" >&2; exit 2; }
[[ "$EXTRACT_SEKAI" =~ ^[01]$ ]] || { echo "EXTRACT_SEKAI must be 0 or 1" >&2; exit 2; }
[[ ${#datasets[@]} -gt 0 ]] || { echo "DATASETS is empty" >&2; exit 2; }
declare -A seen=()
for dataset in "${datasets[@]}"; do
  [[ "$dataset" == sekai || "$dataset" == dl3dv ]] || { echo "Unknown dataset: $dataset" >&2; exit 2; }
  [[ ! -v "seen[$dataset]" ]] || { echo "Duplicate dataset: $dataset" >&2; exit 2; }
  seen[$dataset]=1
done
if [[ -e "$OUTPUT_ROOT/combined/data" && "$OVERWRITE" != 1 ]]; then
  echo "Combined LMDB already exists; set OVERWRITE=1 to replace it after a successful merge." >&2
  exit 2
fi

sources=()
for dataset in "${datasets[@]}"; do
  if [[ "$BUILD_DATA" == 1 ]]; then
    if [[ "$dataset" == sekai ]]; then
      if [[ "$EXTRACT_SEKAI" == 1 ]]; then
        python Wan21/scripts/data_preprocessing/extract_sekai.py \
          --data_root "${SEKAI_ARCHIVE_ROOT:-data/raw/Sekai}" --output_dir "$SEKAI_DIR" \
          --max_videos "${MAX_VIDEOS:-0}" --skip_existing
      fi
      args=(--data_dir "$SEKAI_DIR" --csv_path "$SEKAI_CSV"
            --clips_per_video "${CLIPS_PER_VIDEO:-1}" --max_videos "${MAX_VIDEOS:-0}")
    else
      args=(--data_dir "$DL3DV_DIR" --clips_per_scene "${CLIPS_PER_SCENE:-1}"
            --max_scenes "${MAX_SCENES:-0}")
    fi
    torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29501}" \
      --nproc_per_node="$NUM_GPUS" \
      "Wan21/scripts/data_preprocessing/build_${dataset}_lmdb.py" \
      "${args[@]}" --output_dir "$OUTPUT_ROOT/$dataset" --vae_path "$VAE_PATH" \
      --frames_per_clip "${FRAMES_PER_CLIP:-77}" --clip_stride "${CLIP_STRIDE:-0}" \
      --target_h "${TARGET_H:-480}" --target_w "${TARGET_W:-832}" "$@"
  fi
  sources+=(--src "$OUTPUT_ROOT/$dataset/data")
done
overwrite_args=()
[[ "$OVERWRITE" == 0 ]] || overwrite_args=(--overwrite)
python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
  "${sources[@]}" --dst "$OUTPUT_ROOT/combined/data" "${overwrite_args[@]}"
