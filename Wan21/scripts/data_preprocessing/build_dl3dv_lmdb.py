#!/usr/bin/env python3
"""
Build a camera-aware LMDB from the DL3DV-10K dataset for Wan + PRoPE training.

Reads RAW frames directly from the DL3DV `images_8/` folder together with the
COLMAP/Nerfstudio `transforms.json` of each scene:

    <scene_root>/<subset>/<hash>/
        images_8/          480P (480x270) PNG frames  frame_00001.png ...
        transforms.json    header: w,h,fl_x,fl_y,cx,cy,k1,k2,p1,p2,camera_model
                           frames[]: file_path, transform_matrix (4x4 c2w)

It produces the exact same output schema as `build_sekai_lmdb.py` /
`build_worldplaygen_lmdb.py` (see `wan_utils/dataset.py::CameraLatentLMDBDataset`):

    latents    -- (N, 20, 16, 60, 104) float16   Wan VAE latent (77 frames -> 20)
    prompts    -- (N,) str                        caption text
    intrinsics -- (N, 4) float32                  [fx, fy, cx, cy] normalized
    poses      -- (N, 20, 7) float32              [tx,ty,tz, qx,qy,qz,qw] w2c

Camera convention (Nerfstudio, as documented by DL3DV):
    - `transform_matrix` is camera-to-world (c2w) in the OpenGL/NeRF convention
      (x right, y up, camera looks down -z).
    - minWM stores w2c in the OpenCV convention (x right, y down, camera looks
      down +z). The conversion is  w2c_cv = diag(1,-1,-1) @ inv(c2w_gl).
    - Intrinsics are normalized to the original sensor: fx=fl_x/w, fy=fl_y/h,
      cx=cx/w, cy=cy/h (normalized intrinsics are scale-invariant, so the 480P
      downsampled images share the same normalized intrinsics as the 4K originals).

One 77-frame window -> 20 latent frames (Wan VAE 4x temporal compression). The
20 per-latent-frame camera poses are sampled at clip frame indices
[start, start+4, ..., start+76] so each latent frame carries the pose of its
temporal position — identical to the sekai builder.

Memory-safe: each rank streams to its own LMDB shard, rank 0 merges at end.

Usage (single or multi GPU):
    python Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py \
        --data_dir  data/raw/DL3DV \
        --output_dir data/processed/stage1/dl3dv \
        --vae_path   checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py \
        --data_dir ... --output_dir ... --vae_path ...
"""

import argparse, os, time
import numpy as np, torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from lmdb_utils import finish_build
from preprocessing_resume import (
    ResumeWriter, add_resume_arguments, build_manifest, configure_reproducibility,
    image_input_paths, seed_job, validate_resume_args,
)
from preprocessing_utils import (
    InvalidSampleError, intrinsics_from_transforms, iter_scenes, load_image_indices,
    load_transforms, report_skip, validate_args, validate_encoded_sample,
    validate_indices, validate_transforms,
)

# Wan VAE import (bypass wan/__init__ to avoid diffusers->torchao chain)
import importlib.util as _ilu
_vae_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "wan", "modules", "vae.py")
_spec = _ilu.spec_from_file_location("wan_vae", _vae_path)
_vae_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
_video_vae = _vae_mod._video_vae

MAX_FRAMES = 77          # frames per clip
N_LATENT = (MAX_FRAMES - 1) // 4 + 1   # 20 latent frames (Wan VAE 4x temporal)
LATENT_FRAME_STRIDE = 4  # latent frame i <-> clip frame 4*i

# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = N_LATENT * 16 * 60 * 104 * 2 + 4 * 4 + N_LATENT * 7 * 4 + 4000

# OpenGL -> OpenCV camera-coordinate transform (flip y and z).
_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

DEFAULT_CAPTION = ("A first-person view of a real-world environment, captured "
                   "with a smoothly moving camera.")


# ---------------------------------------------------------------- frame loading
def load_image_frames(scene_dir, frames_meta, start, target_h=480, target_w=832,
                      frames=MAX_FRAMES):
    """Load `frames` consecutive PNG frames starting at clip index `start`,
    resize, and return [C, F, H, W] in [-1, 1]. Invalid inputs raise InvalidSampleError."""
    return load_image_indices(scene_dir, frames_meta, np.arange(start, start + frames),
                              target_h, target_w)


# ------------------------------------------------------------------ camera utils
def camera_from_transforms(meta, start):
    """Convert DL3DV transforms.json camera params into minWM intrinsics + poses.

    Args:
        meta:  loaded transforms.json dict (header + frames[])
        start: clip frame index where the 77-frame clip begins

    Returns:
        intrinsics: (4,) float32 [fx, fy, cx, cy] normalized
        poses:      (N_LATENT, 7) float32 [tx,ty,tz, qx,qy,qz,qw] w2c,
                    sampled at clip frames [start, start+4, ..., start+76]
    """
    intrinsics = intrinsics_from_transforms(meta)
    frames_meta = meta["frames"]
    indices = validate_indices(start + np.arange(N_LATENT) * LATENT_FRAME_STRIDE,
                               len(frames_meta))

    poses = np.zeros((N_LATENT, 7), dtype=np.float32)
    for i, fi in enumerate(indices):
        c2w = validate_transforms(frames_meta[fi]["transform_matrix"], f"frame {fi}")
        # OpenGL c2w -> OpenCV w2c: w2c = diag(1,-1,-1) @ inv(c2w)
        w2c = _GL2CV @ np.linalg.inv(c2w)
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        poses[i, :3] = t
        poses[i, 3:] = Rotation.from_matrix(R).as_quat()  # [qx,qy,qz,qw]

    return intrinsics, poses


# ------------------------------------------------------------------- Wan VAE
class WanVAE:
    def __init__(self, vae_path, device):
        self.device = device
        mean = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517,
                1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497,
                0.2503, -0.2921]
        std = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052,
               2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
               2.8251, 1.9160]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)
        self.model = _video_vae(
            pretrained_path=vae_path, z_dim=16
        ).eval().requires_grad_(False).to(device)

    @torch.no_grad()
    def encode(self, pixel):
        scale = [self.mean.to(self.device), 1.0 / self.std.to(self.device)]
        z = self.model.encode(pixel.to(self.device), scale).float()
        z = z.permute(0, 2, 1, 3, 4)  # (1,16,F,H,W) -> (1,F,16,H,W)
        return z.half()


# ------------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True,
                   help="DL3DV root (may contain <subset>/<hash>/ subfolders)")
    p.add_argument("--output_dir", required=True,
                   help="output dir; merged LMDB lands at <output_dir>/data")
    p.add_argument("--vae_path",
                   default="checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--caption", default=DEFAULT_CAPTION,
                   help="caption used for all DL3DV samples (no captions shipped)")
    p.add_argument("--target_h", type=int, default=480)
    p.add_argument("--target_w", type=int, default=832)
    p.add_argument("--frames_per_clip", type=int, default=MAX_FRAMES)
    p.add_argument("--clips_per_scene", type=int, default=1,
                   help="number of clips sampled per scene")
    p.add_argument("--clip_stride", type=int, default=0,
                   help="fixed stride between clips (0 => random window per clip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_scenes", type=int, default=0,
                   help="limit number of scenes; 0 processes all available inputs")
    p.add_argument("--procs_per_gpu", type=int, default=1,
                   help="number of encoding processes sharing each GPU "
                        "(device = local_rank %% num_gpus)")
    add_resume_arguments(p)
    args = p.parse_args()
    validate_args(p, args)
    validate_resume_args(p, args)
    return args


def main():
    global MAX_FRAMES, N_LATENT
    args = parse_args()
    configure_reproducibility()
    MAX_FRAMES = args.frames_per_clip
    N_LATENT = (MAX_FRAMES - 1) // 4 + 1

    # Distributed setup
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    procs_per_gpu = max(1, args.procs_per_gpu)
    num_gpus = max(1, world_size // procs_per_gpu) if world_size > 1 else 1
    device_idx = local_rank % num_gpus
    global_rank = int(os.environ.get("RANK", 0)) if world_size > 1 else 0
    device = torch.device(f"cuda:{device_idx}")

    rng = np.random.RandomState(args.seed + global_rank)

    # Enumerate scenes
    scenes = iter_scenes(args.data_dir)
    if args.max_scenes > 0:
        scenes = scenes[:args.max_scenes]
    if global_rank == 0:
        print(f"Found {len(scenes)} DL3DV scenes under {args.data_dir}")
        print(f"frames_per_clip={MAX_FRAMES} -> N_LATENT={N_LATENT}")

    # Build clip list: each entry = (scene_dir, meta, caption, start)
    clip_list = []
    skipped = 0
    for scene_dir, transforms_path in tqdm(
            scenes, desc="Discover dl3dv", disable=global_rank != 0, dynamic_ncols=True):
        try:
            meta = load_transforms(transforms_path)
            nf = len(meta["frames"])
            if nf < MAX_FRAMES:
                raise InvalidSampleError(f"scene too short: {nf} < {MAX_FRAMES} frames")
        except InvalidSampleError as exc:
            skipped += 1
            if global_rank == 0:
                report_skip(transforms_path, exc)
            continue
        if args.clip_stride and args.clip_stride > 0:
            starts = list(range(0, nf - MAX_FRAMES + 1, args.clip_stride))
        else:
            n_starts = max(1, nf - MAX_FRAMES)
            k = min(args.clips_per_scene, n_starts)
            starts = rng.choice(n_starts, size=k, replace=False).tolist()
            if k < args.clips_per_scene:
                starts += rng.randint(0, n_starts,
                                      size=args.clips_per_scene - k).tolist()
        for s in starts:
            clip_list.append((scene_dir, meta, args.caption, int(s)))

    if global_rank == 0:
        print(f"Total clips: {len(clip_list)}; skipped during discovery: {skipped}")
    if len(clip_list) == 0:
        raise RuntimeError("No valid clips; check input files and clip length")

    # Shard across GPUs
    if world_size > 1:
        per_gpu = (len(clip_list) + world_size - 1) // world_size
        shard = clip_list[global_rank * per_gpu:(global_rank + 1) * per_gpu]
    else:
        shard = clip_list
    print(f"GPU{local_rank}: {len(shard)} clips to encode")

    rank_map = int(len(shard) * PER_SAMPLE_BYTES * 1.3) + 100_000_000
    source_paths = [
        path for scene, meta, _, start in shard
        for path in image_input_paths(scene, meta["frames"][start:start + MAX_FRAMES])
    ]
    manifest = build_manifest(args, 1, "dl3dv", shard, source_paths, world_size, global_rank, device)
    with ResumeWriter(args.output_dir, global_rank, rank_map, manifest,
                      resume=args.resume) as checkpoint:
        if world_size > 1:
            import torch.distributed as dist, datetime
            torch.cuda.set_device(device_idx)
            backend = "gloo" if procs_per_gpu > 1 else "nccl"
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=4))

        vae = WanVAE(args.vae_path, device) if checkpoint.next_job < len(shard) else None
        t0, initial_count = time.time(), checkpoint.count
        pbar = tqdm(range(checkpoint.next_job, len(shard)), total=len(shard),
                    initial=checkpoint.next_job, desc=f"GPU{local_rank}",
                    disable=global_rank != 0, dynamic_ncols=True)
        for job_index in pbar:
            scene_dir, meta, caption, start = shard[job_index]
            seed_job(args.seed, global_rank, job_index)
            video_tensor = pixel = None
            try:
                intrinsics, poses = camera_from_transforms(meta, start)
                video_tensor = load_image_frames(
                    scene_dir, meta["frames"], start, args.target_h, args.target_w,
                    frames=MAX_FRAMES)
                pixel = video_tensor.unsqueeze(0).to(device)
                del video_tensor; video_tensor = None
                latent_np = vae.encode(pixel).cpu().numpy()[0]
                del pixel; pixel = None
                validate_encoded_sample(latent_np, intrinsics, poses, args.target_h,
                                        args.target_w, expected_latents=N_LATENT)
            except InvalidSampleError as e:
                report_skip(f"{scene_dir} (start={start})", e)
                checkpoint.skip(job_index, e)
                pbar.set_postfix(ok=checkpoint.count, err=checkpoint.errors)
                continue
            finally:
                del video_tensor, pixel
                torch.cuda.empty_cache()

            checkpoint.commit(job_index, {
                "latents": latent_np.tobytes(), "prompts": caption.encode(),
                "intrinsics": intrinsics.tobytes(), "poses": poses.tobytes(),
            })
            if checkpoint.count == 1 and global_rank == 0:
                print(f"\nFirst sample: latent={latent_np.shape} "
                      f"intrinsics={intrinsics} poses={poses.shape}")
            del latent_np, intrinsics, poses
            elapsed = time.time() - t0
            speed = (checkpoint.count - initial_count) / elapsed if elapsed > 0 else 0
            pbar.set_postfix(ok=checkpoint.count, err=checkpoint.errors, speed=f"{speed:.3f}it/s")

        checkpoint.finish()
        checkpoint.close_database()
        print(f"GPU{local_rank}: {checkpoint.count} OK, {checkpoint.errors} errors, "
              f"{time.time() - t0:.0f}s elapsed")
        finish_build(args.output_dir, world_size, global_rank, published=checkpoint.published)


if __name__ == "__main__":
    main()
