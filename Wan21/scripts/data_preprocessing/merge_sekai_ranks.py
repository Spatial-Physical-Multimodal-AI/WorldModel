#!/usr/bin/env python3
"""Merge completed per-rank LMDBs without GPU or distributed initialization.

Accepts Stage 1 and Stage 2 shards, including empty ranks. Incomplete shards fail
explicitly; the source shards and previous output are retained on merge failure.

Usage:
    python Wan21/scripts/data_preprocessing/merge_sekai_ranks.py \
        --input_dir data/processed/stage1/sekai
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil

from lmdb_utils import merge_lmdbs
from preprocessing_resume import completed_shard_metadata, rank_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="directory containing .rank_* shards")
    parser.add_argument("--output", default="data", help="output directory name under input_dir")
    args = parser.parse_args()
    if Path(args.output).name != args.output or args.output in ("", ".", ".."):
        parser.error("output must be a single directory name under input_dir")
    source_root = Path(args.input_dir)
    sources = sorted((path for path in source_root.iterdir()
                      if path.name.startswith(".rank_") and path.is_dir()),
                     key=lambda path: int(path.name.removeprefix(".rank_")))
    if not sources:
        raise RuntimeError(f"No rank shards found in {source_root}")
    if any(path.is_symlink() for path in sources):
        raise ValueError("rank shard directories must not be symlinks")
    if [path.name for path in sources] != [f".rank_{rank}" for rank in range(len(sources))]:
        raise ValueError("rank shards must be consecutive starting at rank zero")
    with ExitStack() as locks:
        for rank in range(len(sources)):
            locks.enter_context(rank_lock(source_root, rank))
        metadata, digests = completed_shard_metadata(sources)
        merge_lmdbs(sources, source_root / args.output, overwrite=True, rank_shards=True,
                    extra_metadata=metadata, row_digests=digests)
        for source in sources:
            shutil.rmtree(source)


if __name__ == "__main__":
    main()
