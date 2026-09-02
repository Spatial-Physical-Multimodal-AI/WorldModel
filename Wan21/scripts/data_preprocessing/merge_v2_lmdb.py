#!/usr/bin/env python3
"""
Merge multiple camera-aware LMDBs (built by build_sekai_lmdb.py and/or
build_dl3dv_lmdb.py) into a single combined training LMDB.

All inputs must share the exact same per-row shapes (they do: latents
(20,16,60,104), prompts (), intrinsics (4,), poses (20,7)); only the row counts
may differ. The rows are streamed so memory stays constant regardless of size.

This is the merge step used to combine the sekai-game-walking LMDB and the
DL3DV LMDB into `./dataset/V2/data`.

Usage:
    python Wan21/scripts/data_preprocessing/merge_v2_lmdb.py \
        --src ./dataset/sekai/data \
        --src ./dataset/DL3DV/data \
        --dst ./dataset/V2/data \
        [--overwrite]
"""

import argparse, os, shutil
import lmdb
from tqdm import tqdm

BATCH = 512
MAP_MULT = 2.2


def read_shape(env, name):
    with env.begin() as txn:
        v = txn.get(f"{name}_shape".encode())
        if v is None:
            raise KeyError(f"missing key: {name}_shape")
        return tuple(map(int, v.decode().split()))


def list_array_names(env):
    out = []
    with env.begin() as txn:
        for k, _ in txn.cursor():
            if k.endswith(b"_shape"):
                out.append(k[:-6].decode())
    out = sorted(set(out))
    if not out:
        raise RuntimeError("no *_shape keys found")
    return out


def safe_mapsize(env):
    ms = env.info().get("map_size", 0)
    return ms if ms and ms > (1 << 30) else (1 << 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", required=True,
                    help="input LMDB dir (repeat for multiple sources)")
    ap.add_argument("--dst", required=True,
                    help="output LMDB dir")
    ap.add_argument("--overwrite", action="store_true",
                    help="remove dst if it already exists")
    args = ap.parse_args()

    srcs = [s for s in args.src if os.path.isfile(os.path.join(s, "data.mdb"))]
    if not srcs:
        print("No valid source LMDBs (each must contain data.mdb).")
        return
    print(f"Merging {len(srcs)} LMDBs -> {args.dst}")

    if os.path.isdir(args.dst):
        if not args.overwrite:
            print(f"dst exists: {args.dst} (pass --overwrite to replace)")
            return
        shutil.rmtree(args.dst)
    os.makedirs(args.dst, exist_ok=True)

    envs = [lmdb.open(s, readonly=True, lock=False, readahead=False,
                      meminit=False) for s in srcs]
    try:
        names0 = list_array_names(envs[0])
        for e in envs[1:]:
            if list_array_names(e) != names0:
                raise RuntimeError("array names mismatch across sources")
        names = names0

        sh0 = {n: read_shape(envs[0], n) for n in names}
        shapes, Ns, mapsum = [], [], 0
        for e in envs:
            mapsum += safe_mapsize(e)
            sh = {n: read_shape(e, n) for n in names}
            N = sh[names[0]][0]
            for n in names:
                if sh[n][0] != N:
                    raise RuntimeError(f"inconsistent N in {e.path()} for '{n}'")
                if sh[n][1:] != sh0[n][1:]:
                    raise RuntimeError(
                        f"shape mismatch for '{n}': {sh0[n]} vs {sh[n]}")
            shapes.append(sh)
            Ns.append(N)

        total = sum(Ns)
        print(f"Total rows: {total}")
        for n in names:
            print(f"  {n}: {sh0[n]}")

        out = lmdb.open(args.dst, map_size=int(mapsum * MAP_MULT) + (1 << 30),
                        subdir=True, lock=True, readahead=False, meminit=False)

        def write_batch(src_txn, src_i0, src_i1, out_offset):
            while True:
                try:
                    with out.begin(write=True) as wtxn:
                        for i in range(src_i0, src_i1):
                            out_i = out_offset + i
                            for arr in names:
                                b = src_txn.get(f"{arr}_{i}_data".encode())
                                if b is None:
                                    raise KeyError(f"missing {arr}_{i}_data")
                                wtxn.put(f"{arr}_{out_i}_data".encode(), b)
                    return
                except lmdb.MapFullError:
                    cur = out.info()["map_size"]
                    out.set_mapsize(int(cur * 1.5) + (1 << 30))

        pbar = tqdm(total=total, desc="merge", unit="row")
        offset = 0
        for idx, (e, N) in enumerate(zip(envs, Ns)):
            rtxn = e.begin()
            for s in range(0, N, BATCH):
                t = min(s + BATCH, N)
                write_batch(rtxn, s, t, offset)
                pbar.update(t - s)
            offset += N
        pbar.close()

        with out.begin(write=True) as wtxn:
            for arr in names:
                new_shape = (total, *sh0[arr][1:])
                wtxn.put(f"{arr}_shape".encode(),
                         (" ".join(map(str, new_shape))).encode())

        out.sync()
        out.close()
        print(f"Done! {total} rows -> {args.dst}")
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
