#!/bin/bash
# =============================================================================
# Stage 1 (bidirectional) checkpoint sweep on demos_sekai.txt
# -----------------------------------------------------------------------------
# Runs checkpoints #1..#8 (steps 001000..008000, saved every 1000 steps) each on
# its OWN GPU, in parallel, to eyeball which training step already shows a
# camera-control effect.
#
# Trajectory: "j*9,l*10"  (左转 9 步 + 右转 10 步)
#   j = yaw left  (左转)
#   l = yaw right (右转)
#   (NOTE: i = pitch UP 抬头, NOT 右转 — "j9i10" would be 左转+抬头)
#   9 + 10 = 19 steps -> 20 poses -> matches --num_output_frames 20
#
# Intrinsics: sekai-style normalized (0.5, 0.8889, 0.5, 0.5)
#   (must match the sekai training distribution; see README.md)
#
# Usage (AFTER stopping training so the 8 GPUs are free):
#   bash Wan21/scripts/inference/run_stage1_ckpt_sweep.sh
#
# Overridable env vars:
#   CKPT_STEPS    space-separated step list (default "1000 2000 ... 8000")
#   FIRST_GPU     first physical GPU index to use (default 0)
#   TRAJECTORY    pose string (default "j*9,l*10")
#   INTRINSICS    "fx,fy,cx,cy" (default "0.5,0.8889,0.5,0.5")
#   SEED          random seed (default 0, identical across ckpts for fair compare)
#   OUTPUT_ROOT   base output dir (default outputs/stage1_ckpt_sweep)
#   LOG_ROOT      base log dir    (default logs/stage1_ckpt_sweep)
# =============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PWD/Wan21:$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_DEBUG=WARN
export WANDB_MODE=offline
# Single-GPU inference via direct python (no torchrun). Drop any stale
# distributed-launch env vars that would otherwise trigger a hanging nccl init.
unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT 2>/dev/null || true

PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/stage1}"
CONFIG_PATH="${CONFIG_PATH:-Wan21/configs/bidirectional_camera_v2.yaml}"
DATA_PATH="${DATA_PATH:-Wan21/prompts/demos_sekai.txt}"
TRAJECTORY="${TRAJECTORY:-i*9,k*10}"
INTRINSICS="${INTRINSICS:-0.5,0.8889,0.5,0.5}"
NUM_OUTPUT_FRAMES="${NUM_OUTPUT_FRAMES:-20}"
SEED="${SEED:-0}"
CKPT_STEPS="${CKPT_STEPS:-1000 2000 3000 4000 5000 6000 7000 8000}"
FIRST_GPU="${FIRST_GPU:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/stage1_ckpt_sweep}"
LOG_ROOT="${LOG_ROOT:-logs/stage1_ckpt_sweep}"

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"

echo "=== Stage 1 checkpoint sweep ==="
echo "  config:     $CONFIG_PATH"
echo "  data:       $DATA_PATH"
echo "  trajectory: $TRAJECTORY"
echo "  intrinsics: $INTRINSICS"
echo "  frames:     $NUM_OUTPUT_FRAMES"
echo "  seed:       $SEED"
echo "  steps:      $CKPT_STEPS"
echo "  GPUs start: $FIRST_GPU"

gpu_idx=$FIRST_GPU
pids=()
for step in $CKPT_STEPS; do
  step_str="$(printf '%06d' "$step")"
  ckpt="$CHECKPOINT_DIR/checkpoint_model_${step_str}/model.pt"
  out_dir="$OUTPUT_ROOT/ckpt_${step_str}"
  log_file="$LOG_ROOT/ckpt_${step_str}.log"

  if [ ! -f "$ckpt" ]; then
    echo "[skip] missing ckpt: $ckpt"
    continue
  fi

  mkdir -p "$out_dir"
  echo "[launch] GPU $gpu_idx  <-  step $step_str  ->  $out_dir  (log: $log_file)"
  (
    echo "GPU: $gpu_idx"
    echo "step: $step_str"
    echo "ckpt: $ckpt"
    echo "trajectory: $TRAJECTORY"
    echo "intrinsics: $INTRINSICS"
    echo "----"
    CUDA_VISIBLE_DEVICES="$gpu_idx" "$PYTHON_BIN" Wan21/wan_inference.py \
      --config_path "$CONFIG_PATH" \
      --output_folder "$out_dir" \
      --checkpoint_path "$ckpt" \
      --data_path "$DATA_PATH" \
      --num_output_frames "$NUM_OUTPUT_FRAMES" \
      --intrinsics "$INTRINSICS" \
      --trajectory "$TRAJECTORY" \
      --seed "$SEED" \
      --sp_size 1
  ) > "$log_file" 2>&1 &
  pids+=("$!")
  gpu_idx=$((gpu_idx + 1))
done

echo "[launched ${#pids[@]} jobs] waiting..."
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [ "$fail" -eq 0 ]; then
  echo "[OK] all done. results under: $OUTPUT_ROOT"
  ls -1 "$OUTPUT_ROOT"
else
  echo "[FAIL] some jobs failed — check logs under: $LOG_ROOT"
  exit 1
fi
