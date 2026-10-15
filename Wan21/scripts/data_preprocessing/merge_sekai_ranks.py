#!/usr/bin/env python3
"""Merge completed per-rank LMDBs without GPU or distributed initialization.

Accepts Stage 1 and Stage 2 shards, including empty ranks. Incomplete shards fail
explicitly; the source shards and previous output are retained on merge failure.

Usage:
    python Wan21/scripts/data_preprocessing/merge_sekai_ranks.py \
        --input_dir data/processed/stage1/sekai
"""

import argparse
from pathlib import Path
import shutil

from lmdb_utils import merge_lmdbs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="directory containing .rank_* shards")
    parser.add_argument("--output", default="data", help="output directory name under input_dir")
    args = parser.parse_args()
    if Path(args.output).name != args.output or args.output in ("", ".", ".."):
        parser.error("output must be a single directory name under input_dir")
    source_root = Path(args.input_dir)
    sources = sorted(path for path in source_root.iterdir()
                     if path.name.startswith(".rank_") and path.is_dir())
    if not sources:
        raise RuntimeError(f"No rank shards found in {source_root}")
    if any(path.is_symlink() for path in sources):
        raise ValueError("rank shard directories must not be symlinks")
    merge_lmdbs(sources, source_root / args.output, overwrite=True, rank_shards=True)
    for source in sources:
        shutil.rmtree(source)


if __name__ == "__main__":
    main()
