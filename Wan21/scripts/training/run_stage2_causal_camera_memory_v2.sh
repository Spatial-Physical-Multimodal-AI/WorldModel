#!/bin/bash
# Fresh packed-memory Stage 2; explicit RESUME_FROM remains supported.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/../../.."; pwd)"
cd "$PROJECT_ROOT"
export CONFIG_PATH="${CONFIG_PATH:-Wan21/configs/causal_camera_memory_v2.yaml}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/stage2/v2_$(date -u +%Y%m%d_%H%M%S)_$$}"
export LOG_DIR="${LOG_DIR:-logs/stage2/$(basename "$CHECKPOINT_DIR")}"
exec bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh "$@"
