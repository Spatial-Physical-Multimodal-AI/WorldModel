#!/usr/bin/env python3
"""
Build camera-aware LMDB from the sekai-game-walking dataset for Wan + PRoPE training.

Reads RAW files directly from `data/raw/sekai-game-walking/`:
    - <stem>.mp4   : 1800 frames @ 30fps, 1920x1080 first-person walking video
    - <stem>.npz   : camera params
                         intrinsic  -- (3, 3) float32 NORMALIZED intrinsics
                                       (K[0,0]=fx/W, K[1,1]=fy/H, K[0,2]=cx/W, K[1,2]=cy/H)
                         extrinsic  -- (1800, 4, 4) float64 w2c view matrices,
                                       one per video frame (frame-aligned with the .mp4)
    - (optional) CSV with columns videoFile,cameraFile,caption,... used as prompts.

It follows the exact same output schema as `build_worldplaygen_lmdb.py`
(see `wan_utils/dataset.py::CameraLatentLMDBDataset`):

    latents    -- (N, 20, 16, 60, 104) float16   Wan VAE latent (77 video frames -> 20)
    prompts    -- (N,) str                        caption text
    intrinsics -- (N, 4) float32                  [fx, fy, cx, cy] normalized
    poses      -- (N, 20, 7) float32              [tx,ty,tz, qx,qy,qz,qw] w2c (per latent frame)

Camera convention (verified experimentally): the `.npz` `extrinsic` is already a
world-to-camera (w2c) matrix with the camera looking down its +z axis (standard
OpenCV convention), matching minWM's existing poses. Therefore it is converted
directly:  tx,ty,tz = E[:3,3] ; quat = Rotation(E[:3,:3]).as_quat().
The intrinsics are already normalized, so they are copied straight from the 3x3 K.

One 77-frame window -> 20 latent frames (Wan VAE 4x temporal compression).  The
20 per-latent-frame camera poses are sampled at video frame indices
[start, start+4, ..., start+76] so each latent frame carries the camera pose of
its temporal position.

Memory-safe: each rank streams to its own LMDB shard, rank 0 merges at end.

Usage (single or multi GPU):
    python Wan21/scripts/data_preprocessing/build_sekai_lmdb.py \
        --data_dir  data/raw/sekai-game-walking \
        --csv_path  data/raw/sekai-game-walking/train/sekai-game-walking.csv \
        --output_dir data/processed/stage1/sekai \
        --vae_path   checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_sekai_lmdb.py \
        --data_dir ... --csv_path ... --output_dir ... --vae_path ...
"""

import argparse, os, time
import numpy as np, torch
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from lmdb_utils import finish_build
from preprocessing_resume import (
    ResumeWriter, add_resume_arguments, build_manifest, configure_reproducibility,
    seed_job, validate_resume_args,
)
from preprocessing_utils import (
    InvalidSampleError, load_sekai_camera, load_video_indices, read_captions,
    report_skip, validate_args, validate_encoded_sample, video_frame_count,
)

# Wan VAE import (bypass wan/__init__ to avoid diffusers->torchao chain)
import importlib.util as _ilu
_vae_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "wan", "modules", "vae.py")
_spec = _ilu.spec_from_file_location("wan_vae", _vae_path)
_vae_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
_video_vae = _vae_mod._video_vae

MAX_FRAMES = 77          # video frames per clip
N_LATENT = (MAX_FRAMES - 1) // 4 + 1   # 20 latent frames (Wan VAE 4x temporal)
LATENT_FRAME_STRIDE = 4  # latent frame i <-> video frame 4*i within the clip

# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = N_LATENT * 16 * 60 * 104 * 2 + 4 * 4 + N_LATENT * 7 * 4 + 4000


# ---------------------------------------------------------------- video loading
def load_video_frames(video_path, start, target_h=480, target_w=832,
                      frames=MAX_FRAMES):
    """Load `frames` frames of `video_path` starting at `start`, resize, and
    return [C, F, H, W] in [-1, 1]. Invalid inputs raise InvalidSampleError."""
    return load_video_indices(video_path, np.arange(start, start + frames),
                              target_h, target_w)


# ------------------------------------------------------------------ camera utils
def camera_from_npz(npz_path, start):
    """Convert sekai .npz camera params into minWM intrinsics + poses.

    Args:
        npz_path: path to `<stem>.npz` (keys: intrinsic (3,3) normalized, extrinsic (T,4,4) w2c)
        start:    video frame index where the 77-frame clip begins

    Returns:
        intrinsics: (4,) float32 [fx, fy, cx, cy] normalized
        poses:      (N_LATENT, 7) float32 [tx,ty,tz, qx,qy,qz,qw] w2c,
                    sampled at video frames [start, start+4, ..., start+76]
    """
    intrinsics, E = load_sekai_camera(npz_path, np.arange(start, start + MAX_FRAMES))

    poses = np.zeros((N_LATENT, 7), dtype=np.float32)
    for i in range(N_LATENT):
        fi = start + i * LATENT_FRAME_STRIDE
        M = E[fi]
        R = M[:3, :3]
        t = M[:3, 3]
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
                   help="directory containing paired Sekai MP4/NPZ files")
    p.add_argument("--csv_path", default="",
                   help="optional sekai train CSV for captions")
    p.add_argument("--output_dir", required=True,
                   help="output dir; merged LMDB lands at <output_dir>/data")
    p.add_argument("--vae_path",
                   default="checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--target_h", type=int, default=480)
    p.add_argument("--target_w", type=int, default=832)
    p.add_argument("--frames_per_clip", type=int, default=MAX_FRAMES)
    p.add_argument("--clips_per_video", type=int, default=1,
                   help="number of clips sampled per video")
    p.add_argument("--clip_stride", type=int, default=0,
                   help="fixed stride between clips (0 => random window per clip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_videos", type=int, default=0,
                   help="limit number of videos; 0 processes all available inputs")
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
    # Map multiple ranks onto the same GPU: rank r uses GPU (r % num_gpus)
    num_gpus = max(1, world_size // procs_per_gpu) if world_size > 1 else 1
    device_idx = local_rank % num_gpus
    global_rank = int(os.environ.get("RANK", 0)) if world_size > 1 else 0
    device = torch.device(f"cuda:{device_idx}")

    rng = np.random.RandomState(args.seed + global_rank)

    # Enumerate video/npz pairs
    stems = sorted({os.path.splitext(f)[0]
                    for f in os.listdir(args.data_dir)
                    if f.endswith(".mp4")})
    if args.max_videos > 0:
        stems = stems[:args.max_videos]
    captions = read_captions(args.csv_path)
    if global_rank == 0:
        print(f"Found {len(stems)} videos in {args.data_dir}")
        print(f"frames_per_clip={MAX_FRAMES} -> N_LATENT={N_LATENT}")

    # Build clip list: each entry = (video_path, npz_path, caption, start)
    clip_list = []
    skipped = 0
    for stem in tqdm(stems, desc="Discover sekai", disable=global_rank != 0, dynamic_ncols=True):
        vp = os.path.join(args.data_dir, stem + ".mp4")
        npz = os.path.join(args.data_dir, stem + ".npz")
        try:
            if not os.path.isfile(npz):
                raise InvalidSampleError(f"missing camera NPZ: {npz}")
            nf = video_frame_count(vp)
            if nf < MAX_FRAMES:
                raise InvalidSampleError(f"video too short: {nf} < {MAX_FRAMES} frames")
        except InvalidSampleError as exc:
            skipped += 1
            if global_rank == 0:
                report_skip(vp, exc)
            continue
        cap_txt = captions.get(stem, "")
        if not cap_txt:
            cap_txt = ("First-person view of walking through an environment "
                       "in a game, captured with a smoothly moving camera.")
        if args.clip_stride and args.clip_stride > 0:
            starts = list(range(0, nf - MAX_FRAMES + 1, args.clip_stride))
        else:
            # Independent random windows (distinct) so clips_per_video yields diversity
            n_starts = max(1, nf - MAX_FRAMES)
            k = min(args.clips_per_video, n_starts)
            starts = rng.choice(n_starts, size=k, replace=False).tolist()
            if k < args.clips_per_video:
                starts += rng.randint(0, n_starts,
                                      size=args.clips_per_video - k).tolist()
        for s in starts:
            clip_list.append((vp, npz, cap_txt, int(s)))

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
    source_paths = [path for vp, npz, _, _ in shard for path in (vp, npz)]
    manifest = build_manifest(args, 1, "sekai", shard, source_paths, world_size, global_rank, device)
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
            vp, npz, caption, start = shard[job_index]
            seed_job(args.seed, global_rank, job_index)
            video_tensor = pixel = None
            try:
                intrinsics, poses = camera_from_npz(npz, start)
                video_tensor = load_video_frames(
                    vp, start, args.target_h, args.target_w, frames=MAX_FRAMES)
                pixel = video_tensor.unsqueeze(0).to(device)
                del video_tensor; video_tensor = None
                latent_np = vae.encode(pixel).cpu().numpy()[0]
                del pixel; pixel = None
                validate_encoded_sample(latent_np, intrinsics, poses, args.target_h,
                                        args.target_w, expected_latents=N_LATENT)
            except InvalidSampleError as e:
                report_skip(f"{vp} (start={start})", e)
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
