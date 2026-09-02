#!/usr/bin/env python3
"""
Merge per-rank LMDB shards (.rank_*) produced by build_dl3dv_lmdb.py into a
single training LMDB (data/).

This is the DL3DV counterpart of `merge_sekai_ranks.py`. It is an *offline*
safety net: `build_dl3dv_lmdb.py` normally merges its own shards at the end, but
if the distributed build is interrupted after encoding (e.g. the process is
killed mid-merge), the `.rank_*` shards are already complete and valid — run this
tool to finish the job without re-encoding and without any distributed/NCCL
calls.

The shard format is identical to the sekai builder:
    __count__ / __lat_shape__ / __intr_shape__ / __poses_shape__
    latents_{i}_data, prompts_{i}_data, intrinsics_{i}_data, poses_{i}_data

Usage:
    python Wan21/scripts/data_preprocessing/merge_dl3dv_ranks.py \
        --input_dir ./dataset/DL3DV
"""

import argparse, os, shutil
import lmdb
from tqdm import tqdm

# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = 20 * 16 * 60 * 104 * 2 + 4 * 4 + 20 * 7 * 4 + 4000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True,
                    help="dir containing .rank_* shards (and where data/ is created)")
    ap.add_argument("--output", default="data",
                    help="output LMDB dir name under input_dir")
    args = ap.parse_args()

    input_dir = args.input_dir
    rank_dirs = sorted(d for d in os.listdir(input_dir)
                       if d.startswith(".rank_") and os.path.isdir(os.path.join(input_dir, d)))
    if not rank_dirs:
        print("No .rank_* shards found. Nothing to do.")
        return
    print(f"Found {len(rank_dirs)} rank shards")

    # Gather metadata
    total = 0
    lat_shape = intr_shape = poses_shape = None
    bad = []
    for d in rank_dirs:
        try:
            env = lmdb.open(os.path.join(input_dir, d), readonly=True, lock=False)
            with env.begin() as txn:
                c = int(txn.get(b"__count__").decode())
                if lat_shape is None:
                    lat_shape = tuple(map(int, txn.get(b"__lat_shape__").decode().split()))
                    intr_shape = tuple(map(int, txn.get(b"__intr_shape__").decode().split()))
                    poses_shape = tuple(map(int, txn.get(b"__poses_shape__").decode().split()))
                total += c
            env.close()
        except Exception as e:
            bad.append((d, str(e)[:80]))
    if bad:
        print("Incomplete/corrupt shards:", bad)
        return
    print(f"Total samples: {total}, lat_shape={lat_shape}")

    # Replace existing output (old dataset) — keep a backup aside
    final_dir = os.path.join(input_dir, args.output)
    if os.path.isdir(final_dir):
        backup = final_dir + ".old"
        if os.path.isdir(backup):
            shutil.rmtree(backup)
        os.rename(final_dir, backup)
        print(f"Existing {args.output} moved to {backup}")

    fmap = int(total * PER_SAMPLE_BYTES * 1.3) + 1_000_000_000
    env = lmdb.open(final_dir, map_size=fmap, subdir=True)

    gi = 0
    for d in tqdm(rank_dirs, desc="Merge"):
        rd = os.path.join(input_dir, d)
        renv = lmdb.open(rd, readonly=True, lock=False)
        with renv.begin() as rtxn:
            rc = int(rtxn.get(b"__count__").decode())
            for j in range(rc):
                lat = rtxn.get(f"latents_{j}_data".encode())
                cap = rtxn.get(f"prompts_{j}_data".encode())
                intr = rtxn.get(f"intrinsics_{j}_data".encode())
                pos = rtxn.get(f"poses_{j}_data".encode())
                with env.begin(write=True) as wtxn:
                    wtxn.put(f"latents_{gi}_data".encode(), lat)
                    wtxn.put(f"prompts_{gi}_data".encode(), cap)
                    wtxn.put(f"intrinsics_{gi}_data".encode(), intr)
                    wtxn.put(f"poses_{gi}_data".encode(), pos)
                gi += 1
        renv.close()
        shutil.rmtree(rd)

    with env.begin(write=True) as txn:
        txn.put(b"latents_shape", f"{total} {' '.join(map(str, lat_shape))}".encode())
        txn.put(b"prompts_shape", f"{total}".encode())
        txn.put(b"intrinsics_shape", f"{total} {' '.join(map(str, intr_shape))}".encode())
        txn.put(b"poses_shape", f"{total} {' '.join(map(str, poses_shape))}".encode())
    env.sync(); env.close()
    print(f"Done! {total} samples -> {final_dir}")


if __name__ == "__main__":
    main()
