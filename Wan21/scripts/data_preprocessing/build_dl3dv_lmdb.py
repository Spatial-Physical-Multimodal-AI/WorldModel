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
        --data_dir  /home/lmy/lmy/datasets/DL3DV \
        --output_dir ./dataset/DL3DV \
        --vae_path   Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_dl3dv_lmdb.py \
        --data_dir ... --output_dir ... --vae_path ...
"""

import argparse, os, shutil, time, json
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
    import cv2
except ImportError:
    cv2 = None

MAX_FRAMES = 77          # frames per clip
N_LATENT = (MAX_FRAMES - 1) // 4 + 1   # 20 latent frames (Wan VAE 4x temporal)
LATENT_FRAME_STRIDE = 4  # latent frame i <-> clip frame 4*i

# bytes per sample for LMDB map_size estimation
PER_SAMPLE_BYTES = N_LATENT * 16 * 60 * 104 * 2 + 4 * 4 + N_LATENT * 7 * 4 + 4000

# OpenGL -> OpenCV camera-coordinate transform (flip y and z).
_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

DEFAULT_CAPTION = ("A first-person view of a real-world environment, captured "
                   "with a smoothly moving camera.")


# ---------------------------------------------------------------- scene utils
def iter_scenes(data_dir):
    """Yield (scene_dir, transforms_json_path) for every DL3DV scene under
    `data_dir`, recursively (handles both `.../<hash>/` and `.../<subset>/<hash>/`)."""
    out = []
    for root, dirs, files in os.walk(data_dir):
        if "transforms.json" in files:
            out.append((root, os.path.join(root, "transforms.json")))
    return sorted(out)


def load_transforms(transforms_path):
    with open(transforms_path, encoding="utf-8") as f:
        return json.load(f)


def images_dir(scene_dir):
    """Resolve the frames directory (480P release uses images_8/, others images/)."""
    for name in ("images_8", "images"):
        d = os.path.join(scene_dir, name)
        if os.path.isdir(d):
            return d
    return None


def resolve_frame_path(scene_dir, file_path):
    """Map a transforms.json file_path ('images/frame_XXXXX.png') to a real file."""
    base = os.path.basename(file_path)
    d = images_dir(scene_dir)
    if d is None:
        return None
    return os.path.join(d, base)


# ---------------------------------------------------------------- frame loading
def load_image_frames(scene_dir, frames_meta, start, target_h=480, target_w=832,
                      frames=MAX_FRAMES):
    """Load `frames` consecutive PNG frames starting at clip index `start`,
    resize, and return [C, F, H, W] in [-1, 1]. Returns None if out of range."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for DL3DV frame loading")
    if start + frames > len(frames_meta):
        return None
    buf = []
    for i in range(start, start + frames):
        path = resolve_frame_path(scene_dir, frames_meta[i]["file_path"])
        if path is None or not os.path.isfile(path):
            return None
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        buf.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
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
def intrinsics_from_transforms(meta):
    """Normalized intrinsics [fx, fy, cx, cy] from a transforms.json header."""
    w = float(meta["w"])
    h = float(meta["h"])
    return np.array([meta["fl_x"] / w, meta["fl_y"] / h,
                     meta["cx"] / w, meta["cy"] / h], dtype=np.float32)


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

    poses = np.zeros((N_LATENT, 7), dtype=np.float32)
    for i in range(N_LATENT):
        fi = start + i * LATENT_FRAME_STRIDE
        fi = min(fi, len(frames_meta) - 1)
        c2w = np.array(frames_meta[fi]["transform_matrix"], dtype=np.float64)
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
                   default="wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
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
    p.add_argument("--max_scenes", type=int, default=-1,
                   help="limit number of scenes (for smoke tests)")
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
    num_gpus = max(1, world_size // procs_per_gpu) if world_size > 1 else 1
    device_idx = local_rank % num_gpus
    if world_size > 1:
        import torch.distributed as dist, datetime
        torch.cuda.set_device(device_idx)
        backend = "gloo" if procs_per_gpu > 1 else "nccl"
        dist.init_process_group(backend=backend,
                                timeout=datetime.timedelta(hours=4))
        global_rank = dist.get_rank()
    else:
        global_rank = 0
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
    for scene_dir, transforms_path in scenes:
        meta = load_transforms(transforms_path)
        nf = len(meta["frames"])
        if nf < MAX_FRAMES:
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

    # Each rank streams into its own LMDB shard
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
    for (scene_dir, meta, caption, start) in pbar:
        try:
            video_tensor = load_image_frames(
                scene_dir, meta["frames"], start, args.target_h, args.target_w,
                frames=MAX_FRAMES)
            if video_tensor is None:
                errors += 1; continue
            pixel = video_tensor.unsqueeze(0).to(device)
            del video_tensor; video_tensor = None
            latent_np = vae.encode(pixel).cpu().numpy()[0]
            del pixel; pixel = None
            intrinsics, poses = camera_from_transforms(meta, start)
        except Exception as e:
            print(f"Error {scene_dir}: {e}")
            errors += 1; continue
        finally:
            torch.cuda.empty_cache()

        if latent_np.shape[0] != N_LATENT:
            print(f"Latent frame mismatch {scene_dir}: {latent_np.shape[0]} != {N_LATENT}")
            errors += 1; continue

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
            txn.put(b"__lat_shape__", " ".join(map(str, first_shape[0])).encode())
            txn.put(b"__intr_shape__", " ".join(map(str, first_shape[1])).encode())
            txn.put(b"__poses_shape__", " ".join(map(str, first_shape[2])).encode())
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
