#!/usr/bin/env python3
"""
Convert a DL3DV `transforms.json` into a sekai-style `.npz` camera file so it can
be consumed directly by `wan_inference.py` (`--intrinsics` / `--trajectory_npz`).

The existing inference code already accepts a sekai `.npz` with two keys:
    intrinsic -- (3,3) float32 NORMALIZED intrinsics
    extrinsic -- (T,4,4) float32 w2c view matrices (OpenCV, camera looks +z)

This script performs the exact same conversion used by `build_dl3dv_lmdb.py`:
    - intrinsics: fx=fl_x/w, fy=fl_y/h, cx=cx/w, cy=cy/h
    - poses:      OpenGL c2w -> OpenCV w2c = diag(1,-1,-1) @ inv(c2w)

Usage:
    python Wan21/scripts/inference/dl3dv_to_npz.py \
        --transforms_json data/raw/DL3DV/1K/<scene_id>/transforms.json \
        --output outputs/dl3dv_scene.npz \
        [--max_frames 77]
"""

import argparse, json, os
import numpy as np

_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms_json", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_frames", type=int, default=0,
                    help="keep at most this many frames (0 = all)")
    args = ap.parse_args()

    with open(args.transforms_json, encoding="utf-8") as f:
        meta = json.load(f)

    w = float(meta["w"])
    h = float(meta["h"])
    fx = meta["fl_x"] / w
    fy = meta["fl_y"] / h
    cx = meta["cx"] / w
    cy = meta["cy"] / h
    intrinsic = np.array([[fx, 0.0, cx],
                          [0.0, fy, cy],
                          [0.0, 0.0, 1.0]], dtype=np.float32)

    frames = meta["frames"]
    if args.max_frames and args.max_frames > 0:
        frames = frames[:args.max_frames]
    T = len(frames)

    extrinsic = np.zeros((T, 4, 4), dtype=np.float32)
    for i, fr in enumerate(frames):
        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        w2c = _GL2CV @ np.linalg.inv(c2w)
        extrinsic[i] = w2c.astype(np.float32)

    np.savez(args.output, intrinsic=intrinsic, extrinsic=extrinsic)
    print(f"Wrote {args.output}: intrinsic={intrinsic.tolist()}, "
          f"extrinsic={extrinsic.shape}")


if __name__ == "__main__":
    main()
