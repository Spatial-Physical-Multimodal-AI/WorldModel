#!/usr/bin/env python3
"""Merge camera-aware LMDBs from either preprocessing stage.

Sources must use the same schema and spatial dimensions. Stage 2 lengths remain
per-sample; Stage 1 clip lengths must match. All rows are validated before the
staged database replaces the destination.

Usage:
    python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
        --src data/processed/stage1/sekai/data \
        --src data/processed/stage1/dl3dv/data \
        --dst data/processed/stage1/combined/data \
        [--overwrite]
"""

import argparse
from omegaconf import OmegaConf

from lmdb_utils import merge_lmdbs
from wan_utils.stage2_data import validate_lmdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", action="append", required=True,
                        help="input LMDB dir (repeat for multiple sources)")
    parser.add_argument("--dst", required=True, help="output LMDB dir")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing output only after a successful merge")
    parser.add_argument("--training_config", help="validate Stage 2 curriculum coverage before publishing")
    args = parser.parse_args()
    validator = None
    if args.training_config:
        config = OmegaConf.load(args.training_config)
        validator = lambda path: validate_lmdb(path, config)
    merge_lmdbs(args.src, args.dst, overwrite=args.overwrite, validate_output=validator)


if __name__ == "__main__":
    main()
