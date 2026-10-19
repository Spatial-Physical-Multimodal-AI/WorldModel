#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

NUM_GPUS=${NUM_GPUS:-8}
RESUME=${RESUME:-1}
OUTPUT_ROOT=${OUTPUT_ROOT:-data/processed/stage2}
SEKAI_DIR=${SEKAI_DIR:-data/raw/sekai-game-walking}
SEKAI_CSV=${SEKAI_CSV-"$SEKAI_DIR/train/sekai-game-walking.csv"}
DL3DV_DIR=${DL3DV_DIR:-data/raw/DL3DV}
VAE_PATH=${VAE_PATH:-checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}
CONFIG_PATH=${CONFIG_PATH:-Wan21/configs/causal_camera_memory.yaml}
BUILD_DATA=${BUILD_DATA:-1}
EXTRACT_SEKAI=${EXTRACT_SEKAI:-0}
read -r -a datasets <<< "${DATASETS:-sekai dl3dv}"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
Usage: bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh [builder arguments]

Defaults: 8 GPUs, full Sekai + DL3DV, existing captions, automatic resume.
RESUME=1          Continue checkpoints, reuse completed data, or start if absent.
RESUME=0          Discard rank checkpoints and rebuild the selected datasets.
NUM_GPUS=8        GPU process count; CUDA_VISIBLE_DEVICES selects the devices.
DATASETS="sekai dl3dv"   Dataset selection.
DATASETS=dl3dv    Build/resume only the DL3DV source; leave combined untouched.
OUTPUT_ROOT=data/processed/stage2
MAX_VIDEOS=0 MAX_SCENES=0   Full inputs; use a separate OUTPUT_ROOT for small tests.
BUILD_DATA=0      Merge existing source datasets without encoding.
EXTRACT_SEKAI=1   Extract/verify source files before encoding (default: 0).

CONFIG_PATH=Wan21/configs/causal_camera_memory.yaml
FPS, resolution and window lengths come from this training configuration.
Other overrides: SEKAI_DIR, SEKAI_CSV (empty disables CSV), DL3DV_DIR, VAE_PATH,
TARGET_H, TARGET_W, TARGET_FPS, TARGET_FRAMES, MIN_LATENTS, MASTER_PORT.
Single-node rendezvous uses 127.0.0.1; status communication uses Gloo on lo
(override GLOO_SOCKET_IFNAME if needed). GPU encoding is unchanged.
Extra CLI arguments are passed to both builds.
Only rebuild when no training process is reading these output databases.
EOF
  exit 0
fi
[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_GPUS must be positive" >&2; exit 2; }
[[ "$BUILD_DATA" =~ ^[01]$ ]] || { echo "BUILD_DATA must be 0 or 1" >&2; exit 2; }
[[ "$EXTRACT_SEKAI" =~ ^[01]$ ]] || { echo "EXTRACT_SEKAI must be 0 or 1" >&2; exit 2; }
[[ "$RESUME" =~ ^[01]$ ]] || { echo "RESUME must be 0 or 1" >&2; exit 2; }
[[ ${#datasets[@]} -gt 0 ]] || { echo "DATASETS is empty" >&2; exit 2; }
declare -A seen=()
for dataset in "${datasets[@]}"; do
  [[ "$dataset" == sekai || "$dataset" == dl3dv ]] || { echo "Unknown dataset: $dataset" >&2; exit 2; }
  [[ ! -v "seen[$dataset]" ]] || { echo "Duplicate dataset: $dataset" >&2; exit 2; }
  seen[$dataset]=1
done
echo "Stage 2 preprocessing: GPUs=$NUM_GPUS, datasets=${datasets[*]}, RESUME=$RESUME, output=$OUTPUT_ROOT"

sources=()
contract_args=(--training_config "$CONFIG_PATH")
if [[ "$RESUME" == 1 ]]; then
  contract_args+=(--resume)
else
  contract_args+=(--no-resume)
fi
[[ -z "${TARGET_FPS:-}" ]] || contract_args+=(--target_fps "$TARGET_FPS")
[[ -z "${TARGET_FRAMES:-}" ]] || contract_args+=(--target_frames "$TARGET_FRAMES")
[[ -z "${MIN_LATENTS:-}" ]] || contract_args+=(--min_latents "$MIN_LATENTS")
[[ -z "${TARGET_H:-}" ]] || contract_args+=(--target_h "$TARGET_H")
[[ -z "${TARGET_W:-}" ]] || contract_args+=(--target_w "$TARGET_W")
for dataset in "${datasets[@]}"; do
  if [[ "$BUILD_DATA" == 1 ]]; then
    if [[ "$dataset" == sekai ]]; then
      if [[ "$EXTRACT_SEKAI" == 1 ]]; then
        python Wan21/scripts/data_preprocessing/extract_sekai.py \
          --data_root "${SEKAI_ARCHIVE_ROOT:-data/raw/Sekai}" --output_dir "$SEKAI_DIR" \
          --max_videos "${MAX_VIDEOS:-0}" --skip_existing
      fi
      args=(--data_dir "$SEKAI_DIR" --csv_path "$SEKAI_CSV" --max_videos "${MAX_VIDEOS:-0}")
    else
      args=(--data_dir "$DL3DV_DIR" --max_videos "${MAX_SCENES:-0}")
    fi
    torchrun --nnodes=1 --rdzv_backend=static \
      --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29502}" \
      --nproc_per_node="$NUM_GPUS" \
      Wan21/scripts/data_preprocessing/build_long_lmdb.py \
      --dataset "$dataset" "${args[@]}" --output_dir "$OUTPUT_ROOT/$dataset" \
      --vae_path "$VAE_PATH" "${contract_args[@]}" "$@"
  fi
  sources+=(--src "$OUTPUT_ROOT/$dataset/data")
done
if [[ "$BUILD_DATA" == 1 && "${#datasets[@]}" == 1 && "${datasets[0]}" == dl3dv ]]; then
  echo "DL3DV source ready: $OUTPUT_ROOT/dl3dv/data; combined was not changed."
  echo "After both sources are ready, merge them with the same OUTPUT_ROOT:"
  echo 'BUILD_DATA=0 DATASETS="sekai dl3dv" bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh'
  exit 0
fi
python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
  "${sources[@]}" --dst "$OUTPUT_ROOT/combined/data" --overwrite \
  --training_config "$CONFIG_PATH"
