#!/usr/bin/env python3
"""
Build camera-aware LMDB from the sekai-game-walking dataset for Wan + PRoPE training.

Reads RAW files directly from the sekai-game-walking `extracted/` folder:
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
        --data_dir  /home/lmy/lmy/datasets/sekai-game-walking/extracted/sekai-game-walking \
        --csv_path  /home/lmy/lmy/datasets/sekai-game-walking/train/sekai-game-walking.csv \
        --output_dir ./dataset/SekaiGameWalking \
        --vae_path   Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_sekai_lmdb.py \
        --data_dir ... --csv_path ... --output_dir ... --vae_path ...
"""

import argparse, csv, os, re, shutil, time
import lmdb, numpy as np, torch, torch.nn.functional as F
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# Wan VAE import (bypass wan/__init__ to avoid diffusers->torchao chain)
import importlib.util as _ilu
_vae_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "wan", "modules", "vae.py")
_spec = _ilu.spec_from_file_location("wan_vae", _vae_path)
_vae_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
_video_vae = _vae_mod._video_vae

try:
    import decord; decord.bridge.set_bridge("torch"); USE_DECORD = True
except ImportError:
    USE_DECORD = False; import cv2

MAX_FRAMES = 77          # video frames per clip
N_LATENT = (MAX_FRAMES - 1) // 4 + 1   # 20 latent frames (Wan VAE 4x temporal)
LATENT_FRAME_STRIDE = 4  # latent frame i <-> video frame 4*i within the clip

# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = N_LATENT * 16 * 60 * 104 * 2 + 4 * 4 + N_LATENT * 7 * 4 + 4000


# ---------------------------------------------------------------- video loading
def load_video_frames(video_path, start, target_h=480, target_w=832,
                      frames=MAX_FRAMES):
    """Load `frames` frames of `video_path` starting at `start`, resize, and
    return [C, F, H, W] in [-1, 1]. Returns None if the clip is out of range."""
    if USE_DECORD:
        vr = decord.VideoReader(video_path)
        if start + frames > len(vr):
            return None
        batch = vr.get_batch(list(range(start, start + frames)))
        if isinstance(batch, torch.Tensor):
            batch = batch.numpy()
        tensor = torch.from_numpy(batch).float().permute(3, 0, 1, 2)
    else:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start + frames > total:
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        buf = []
        for _ in range(frames):
            ret, frame = cap.read()
            if not ret:
                cap.release()
                return None
            buf.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        tensor = torch.from_numpy(np.stack(buf)).float().permute(3, 0, 1, 2)
    if tensor.shape[2] != target_h or tensor.shape[3] != target_w:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(tensor.shape[1], target_h, target_w),
            mode="trilinear", align_corners=False,
        ).squeeze(0)
    tensor = (tensor / 255.0 - 0.5) * 2.0
    return tensor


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
    data = np.load(npz_path)
    K = data["intrinsic"].astype(np.float32)      # (3,3) normalized intrinsics
    E = data["extrinsic"].astype(np.float64)      # (T,4,4) w2c
    T_total = E.shape[0]

    intrinsics = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32)

    poses = np.zeros((N_LATENT, 7), dtype=np.float32)
    for i in range(N_LATENT):
        fi = start + i * LATENT_FRAME_STRIDE
        fi = min(fi, T_total - 1)
        M = E[fi]
        R = M[:3, :3]
        t = M[:3, 3]
        poses[i, :3] = t
        poses[i, 3:] = Rotation.from_matrix(R).as_quat()  # [qx,qy,qz,qw]

    return intrinsics, poses


def read_captions(csv_path):
    """Map video stem -> caption from the sekai CSV (if provided)."""
    captions = {}
    if csv_path and os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stem = os.path.splitext(os.path.basename(row["videoFile"]))[0]
                captions[stem] = row.get("caption", "").strip()
    return captions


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
                   help="sekai-game-walking/extracted/sekai-game-walking directory")
    p.add_argument("--csv_path", default="",
                   help="optional sekai train CSV for captions")
    p.add_argument("--output_dir", required=True,
                   help="output dir; merged LMDB lands at <output_dir>/data")
    p.add_argument("--vae_path",
                   default="wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--target_h", type=int, default=480)
    p.add_argument("--target_w", type=int, default=832)
    p.add_argument("--frames_per_clip", type=int, default=MAX_FRAMES)
    p.add_argument("--clips_per_video", type=int, default=1,
                   help="number of clips sampled per video")
    p.add_argument("--clip_stride", type=int, default=0,
                   help="fixed stride between clips (0 => random window per clip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_videos", type=int, default=-1,
                   help="limit number of videos (for smoke tests)")
    p.add_argument("--procs_per_gpu", type=int, default=1,
                   help="number of encoding processes sharing each GPU "
                        "(device = local_rank % num_gpus)")
    return p.parse_args()


def main():
    global MAX_FRAMES, N_LATENT
    args = parse_args()
    MAX_FRAMES = args.frames_per_clip
    N_LATENT = (MAX_FRAMES - 1) // 4 + 1

    # Distributed setup
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    procs_per_gpu = max(1, args.procs_per_gpu)
    # Map multiple ranks onto the same GPU: rank r uses GPU (r % num_gpus)
    num_gpus = max(1, world_size // procs_per_gpu) if world_size > 1 else 1
    device_idx = local_rank % num_gpus
    if world_size > 1:
        import torch.distributed as dist, datetime
        torch.cuda.set_device(device_idx)
        # NCCL rejects multiple ranks sharing a GPU ("Duplicate GPU detected").
        # Only barrier is used, so gloo (TCP) is safe when PROCS_PER_GPU > 1.
        backend = "gloo" if procs_per_gpu > 1 else "nccl"
        dist.init_process_group(backend=backend,
                                timeout=datetime.timedelta(hours=4))
        global_rank = dist.get_rank()
    else:
        global_rank = 0
    device = torch.device(f"cuda:{device_idx}")

    rng = np.random.RandomState(args.seed + global_rank)

    # Enumerate video/npz pairs
    stems = sorted({os.path.splitext(f)[0]
                    for f in os.listdir(args.data_dir)
                    if f.endswith(".mp4") and os.path.exists(
                        os.path.join(args.data_dir,
                                     os.path.splitext(f)[0] + ".npz"))})
    if args.max_videos > 0:
        stems = stems[:args.max_videos]
    captions = read_captions(args.csv_path)
    if global_rank == 0:
        print(f"Found {len(stems)} video/npz pairs in {args.data_dir}")
        print(f"frames_per_clip={MAX_FRAMES} -> N_LATENT={N_LATENT}")

    # Build clip list: each entry = (video_path, npz_path, caption, start)
    clip_list = []
    for stem in stems:
        vp = os.path.join(args.data_dir, stem + ".mp4")
        npz = os.path.join(args.data_dir, stem + ".npz")
        if USE_DECORD:
            try:
                nf = len(decord.VideoReader(vp))
            except Exception:
                nf = 1800
        else:
            cap = cv2.VideoCapture(vp)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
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
        print(f"Total clips: {len(clip_list)}")
    if len(clip_list) == 0:
        print("No valid clips. Exiting.")
        return

    # Shard across GPUs
    if world_size > 1:
        per_gpu = (len(clip_list) + world_size - 1) // world_size
        shard = clip_list[global_rank * per_gpu:(global_rank + 1) * per_gpu]
    else:
        shard = clip_list
    print(f"GPU{local_rank}: {len(shard)} clips to encode")

    # Init VAE
    vae = WanVAE(args.vae_path, device)

    # Each rank streams into its own LMDB shard (no memory buildup)
    os.makedirs(args.output_dir, exist_ok=True)
    rank_dir = os.path.join(args.output_dir, f".rank_{global_rank}")
    os.makedirs(rank_dir, exist_ok=True)
    rank_map = int(len(shard) * PER_SAMPLE_BYTES * 1.3) + 100_000_000
    rank_env = lmdb.open(rank_dir, map_size=rank_map, subdir=True)

    count = 0
    errors = 0
    first_shape = None
    t0 = time.time()

    pbar = tqdm(shard, desc=f"GPU{local_rank}", disable=(global_rank != 0),
                dynamic_ncols=True)
    for (vp, npz, caption, start) in pbar:
        try:
            video_tensor = load_video_frames(
                vp, start, args.target_h, args.target_w, frames=MAX_FRAMES)
            if video_tensor is None:
                errors += 1; continue
            pixel = video_tensor.unsqueeze(0).to(device)
            del video_tensor; video_tensor = None
            latent_np = vae.encode(pixel).cpu().numpy()[0]
            del pixel; pixel = None
            intrinsics, poses = camera_from_npz(npz, start)
        except Exception as e:
            print(f"Error {vp}: {e}")
            errors += 1; continue
        finally:
            del video_tensor, pixel
            torch.cuda.empty_cache()

        if latent_np.shape[0] != N_LATENT:
            print(f"Latent frame mismatch {vp}: {latent_np.shape[0]} != {N_LATENT}")
            errors += 1; continue

        # Stream write to per-rank LMDB
        with rank_env.begin(write=True) as txn:
            txn.put(f"latents_{count}_data".encode(), latent_np.tobytes())
            txn.put(f"prompts_{count}_data".encode(), caption.encode())
            txn.put(f"intrinsics_{count}_data".encode(), intrinsics.tobytes())
            txn.put(f"poses_{count}_data".encode(), poses.tobytes())

        if first_shape is None:
            first_shape = (latent_np.shape, intrinsics.shape, poses.shape)
        if count == 0 and local_rank == 0:
            print(f"\nFirst sample: latent={latent_np.shape} "
                  f"intrinsics={intrinsics} poses={poses.shape}")

        del latent_np, intrinsics, poses
        count += 1

        elapsed = time.time() - t0
        speed = (count) / elapsed if elapsed > 0 else 0
        pbar.set_postfix(ok=count, err=errors, speed=f"{speed:.1f}it/s")

    # Write rank metadata
    with rank_env.begin(write=True) as txn:
        txn.put(b"__count__", str(count).encode())
        if first_shape:
            txn.put(b"__lat_shape__",
                    " ".join(map(str, first_shape[0])).encode())
            txn.put(b"__intr_shape__",
                    " ".join(map(str, first_shape[1])).encode())
            txn.put(b"__poses_shape__",
                    " ".join(map(str, first_shape[2])).encode())
    rank_env.sync(); rank_env.close()
    print(f"GPU{local_rank}: {count} OK, {errors} errors, "
          f"{time.time() - t0:.0f}s elapsed")

    # ---- Phase 2: Rank 0 merges per-rank LMDBs (streaming, constant mem) ----
    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()

    if global_rank == 0:
        total = 0
        lat_shape = intr_shape = poses_shape = None
        for r in range(world_size):
            rd = os.path.join(args.output_dir, f".rank_{r}")
            if not os.path.exists(rd):
                continue
            renv = lmdb.open(rd, readonly=True, lock=False)
            with renv.begin() as txn:
                total += int(txn.get(b"__count__").decode())
                if lat_shape is None:
                    ls = txn.get(b"__lat_shape__")
                    if ls:
                        lat_shape = tuple(map(int, ls.decode().split()))
                        intr_shape = tuple(map(int,
                            txn.get(b"__intr_shape__").decode().split()))
                        poses_shape = tuple(map(int,
                            txn.get(b"__poses_shape__").decode().split()))
            renv.close()

        if total == 0:
            print("No valid samples.")
        else:
            print(f"Merging {total} samples ...")
            final_dir = os.path.join(args.output_dir, "data")
            os.makedirs(final_dir, exist_ok=True)
            fmap = int(total * PER_SAMPLE_BYTES * 1.3) + 1_000_000_000
            env = lmdb.open(final_dir, map_size=fmap, subdir=True)

            gi = 0
            for r in tqdm(range(world_size), desc="Merge ranks"):
                rd = os.path.join(args.output_dir, f".rank_{r}")
                if not os.path.exists(rd):
                    continue
                renv = lmdb.open(rd, readonly=True, lock=False)
                with renv.begin() as rtxn:
                    rc = int(rtxn.get(b"__count__").decode())
                    for j in range(rc):
                        lat = rtxn.get(f"latents_{j}_data".encode())
                        cap_ = rtxn.get(f"prompts_{j}_data".encode())
                        intr = rtxn.get(f"intrinsics_{j}_data".encode())
                        pos = rtxn.get(f"poses_{j}_data".encode())
                        with env.begin(write=True) as wtxn:
                            wtxn.put(f"latents_{gi}_data".encode(), lat)
                            wtxn.put(f"prompts_{gi}_data".encode(), cap_)
                            wtxn.put(f"intrinsics_{gi}_data".encode(), intr)
                            wtxn.put(f"poses_{gi}_data".encode(), pos)
                        gi += 1
                renv.close()
                shutil.rmtree(rd)

            with env.begin(write=True) as txn:
                txn.put(b"latents_shape",
                        f"{total} {' '.join(map(str, lat_shape))}".encode())
                txn.put(b"prompts_shape", f"{total}".encode())
                txn.put(b"intrinsics_shape",
                        f"{total} {' '.join(map(str, intr_shape))}".encode())
                txn.put(b"poses_shape",
                        f"{total} {' '.join(map(str, poses_shape))}".encode())
            env.sync(); env.close()
            print(f"Done! {total} samples -> {final_dir}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
