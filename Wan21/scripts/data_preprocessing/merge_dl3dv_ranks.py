#!/usr/bin/env python3
"""Merge completed DL3DV rank shards using the shared camera LMDB schema.

Usage:
    python Wan21/scripts/data_preprocessing/merge_dl3dv_ranks.py \
        --input_dir data/processed/stage1/dl3dv
"""

from merge_sekai_ranks import main


if __name__ == "__main__":
    main()
