#!/usr/bin/env python3
"""Build the Stage 2 **long-sequence** LMDB for the causal memory world model.

This differs from ``build_sekai_lmdb.py`` / ``build_dl3dv_lmdb.py`` (Stage 1) in one
fundamental way: instead of storing many short 20-latent-frame clips, it stores
**whole trajectories** so that the FOV + temporal dual-recall memory mechanism can
select a 24-latent window from a long horizon at training time.

Length justification (see ``docs/stage2_design.md``):
    * 240 latent frames @ Wan VAE 4x temporal compression = 960 video frames
      = 60 s @ 16 fps, matching SANA-WM's 60s/960-frame convention and the
      WorldPlay / Infinite-World minute-level horizon.
    * sekai-game-walking is 1800 frames @ 30 fps (60 s), so it is decimated to
      960 frames (16 fps) -> 240 latent frames.
    * DL3DV scenes are ~300 frames (no fixed fps) -> ~75 latent frames; the memory
      window still works because it only needs ``>= window_frames`` latents.

Output schema (``wan_utils/dataset.py::CameraMemoryLMDBDataset``):

    latents    -- per-row (F_i, 16, 60, 104) float16   variable-length full trajectory
    prompts    -- per-row str
    intrinsics -- per-row (4,) float32                  [fx, fy, cx, cy] normalized
    poses      -- per-row (F_i, 7) float32              [tx,ty,tz, qx,qy,qz,qw] w2c
    lengths    -- per-row (1,) int32                    = [F_i]

Because ``F_i`` varies per sample (sekai 240 vs DL3DV ~75), the ``latents_shape`` /
``poses_shape`` metadata keys store only the fixed dims ``(N, C, H, W)`` / ``(N, 7)``
and the per-frame length is recovered from the ``lengths`` row.

Camera convention is identical to the Stage 1 builders (OpenCV w2c, normalized
intrinsics); ``build_viewmats_and_Ks`` does the first-frame alignment and unit-scale
normalization at load time.

Usage:
    # sekai -> 240-latent trajectories
    python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset sekai \
        --data_dir  /home/lmy/lmy/datasets/sekai-game-walking/extracted/sekai-game-walking \
        --csv_path  /home/lmy/lmy/datasets/sekai-game-walking/train/sekai-game-walking.csv \
        --output_dir ./dataset/SekaiLong --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    # DL3DV -> whole-scene trajectories
    python Wan21/scripts/data_preprocessing/build_long_lmdb.py --dataset dl3dv \
        --data_dir  /home/lmy/lmy/datasets/DL3DV \
        --output_dir ./dataset/DL3DVLong --vae_path Wan21/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth

    torchrun --nproc_per_node=8 Wan21/scripts/data_preprocessing/build_long_lmdb.py \
        --dataset sekai --data_dir ... --output_dir ... --vae_path ...
"""

import argparse, csv, os, shutil, time, json
import math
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
    USE_DECORD = False
    import cv2

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

LATENT_FRAME_STRIDE = 4      # Wan VAE temporal compression (1 latent <- 4 frames)
LATENT_C, LATENT_H, LATENT_W = 16, 60, 104   # Wan VAE latent spatial shape

DEFAULT_SEKAI_CAPTION = ("First-person view of walking through an environment "
                         "in a game, captured with a smoothly moving camera.")
DEFAULT_DL3DV_CAPTION = ("A first-person view of a real-world environment, captured "
                         "with a smoothly moving camera.")

_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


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


# ---------------------------------------------------------------- sekai utils
def read_captions(csv_path):
    captions = {}
    if csv_path and os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stem = os.path.splitext(os.path.basename(row["videoFile"]))[0]
                captions[stem] = row.get("caption", "").strip()
    return captions


def _decimation_indices(nf, target_frames):
    """Evenly spaced frame indices to subsample ``nf`` -> ``target_frames`` frames."""
    if target_frames >= nf:
        return np.arange(nf, dtype=np.int64)
    return np.linspace(0, nf - 1, target_frames).round().astype(np.int64)


def load_sekai_frames(video_path, dec_idx, target_h=480, target_w=832):
    """Load the *decimated* sekai frames -> [C, F, H, W] in [-1, 1]."""
    idx_list = [int(i) for i in dec_idx]
    if USE_DECORD:
        vr = decord.VideoReader(video_path)
        if idx_list[-1] >= len(vr):
            return None
        batch = vr.get_batch(idx_list)
        if isinstance(batch, torch.Tensor):
            batch = batch.numpy()
        tensor = torch.from_numpy(batch).float().permute(3, 0, 1, 2)
    else:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if idx_list[-1] >= total:
            cap.release()
            return None
        buf = []
        for fi in idx_list:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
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


def camera_sekai_long(npz_path, dec_idx, n_latent):
    """intrinsics (4,) + poses (n_latent, 7) for a decimated sekai video."""
    data = np.load(npz_path)
    K = data["intrinsic"].astype(np.float32)      # (3,3) normalized
    E = data["extrinsic"].astype(np.float64)      # (T,4,4) w2c
    T_total = E.shape[0]

    intrinsics = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32)
    poses = np.zeros((n_latent, 7), dtype=np.float32)
    for i in range(n_latent):
        fi = int(dec_idx[min(i * LATENT_FRAME_STRIDE, len(dec_idx) - 1)])
        fi = min(fi, T_total - 1)
        M = E[fi]
        R = M[:3, :3]
        t = M[:3, 3]
        poses[i, :3] = t
        poses[i, 3:] = Rotation.from_matrix(R).as_quat()
    return intrinsics, poses


# ---------------------------------------------------------------- dl3dv utils
def iter_scenes(data_dir):
    out = []
    for root, dirs, files in os.walk(data_dir):
        if "transforms.json" in files:
            out.append((root, os.path.join(root, "transforms.json")))
    return sorted(out)


def images_dir(scene_dir):
    for name in ("images_8", "images"):
        d = os.path.join(scene_dir, name)
        if os.path.isdir(d):
            return d
    return None


def resolve_frame_path(scene_dir, file_path):
    base = os.path.basename(file_path)
    d = images_dir(scene_dir)
    if d is None:
        return None
    return os.path.join(d, base)


def load_dl3dv_frames(scene_dir, frames_meta, target_h=480, target_w=832):
    """Load the *entire* DL3DV scene -> [C, F, H, W] in [-1, 1]."""
    if _cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for DL3DV frame loading")
    buf = []
    for meta in frames_meta:
        path = resolve_frame_path(scene_dir, meta["file_path"])
        if path is None or not os.path.isfile(path):
            return None
        img = _cv2.imread(path, _cv2.IMREAD_COLOR)
        if img is None:
            return None
        buf.append(_cv2.cvtColor(img, _cv2.COLOR_BGR2RGB))
    tensor = torch.from_numpy(np.stack(buf)).float().permute(3, 0, 1, 2)
    if tensor.shape[2] != target_h or tensor.shape[3] != target_w:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(tensor.shape[1], target_h, target_w),
            mode="trilinear", align_corners=False,
        ).squeeze(0)
    tensor = (tensor / 255.0 - 0.5) * 2.0
    return tensor


def camera_dl3dv_long(meta, n_latent):
    intrinsics = np.array([meta["fl_x"] / meta["w"], meta["fl_y"] / meta["h"],
                           meta["cx"] / meta["w"], meta["cy"] / meta["h"]],
                          dtype=np.float32)
    frames_meta = meta["frames"]
    poses = np.zeros((n_latent, 7), dtype=np.float32)
    for i in range(n_latent):
        fi = min(i * LATENT_FRAME_STRIDE, len(frames_meta) - 1)
        c2w = np.array(frames_meta[fi]["transform_matrix"], dtype=np.float64)
        w2c = _GL2CV @ np.linalg.inv(c2w)
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        poses[i, :3] = t
        poses[i, 3:] = Rotation.from_matrix(R).as_quat()
    return intrinsics, poses


# ------------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["sekai", "dl3dv"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--csv_path", default="",
                   help="sekai train CSV for captions (ignored for dl3dv)")
    p.add_argument("--output_dir", required=True,
                   help="output dir; merged LMDB lands at <output_dir>/data")
    p.add_argument("--vae_path",
                   default="wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--target_h", type=int, default=480)
    p.add_argument("--target_w", type=int, default=832)
    p.add_argument("--target_frames", type=int, default=960,
                   help="sekai: decimate to this many video frames (960 -> 240 latents)")
    p.add_argument("--min_latents", type=int, default=28,
                   help="skip trajectories shorter than this many latent frames")
    p.add_argument("--caption", default=DEFAULT_DL3DV_CAPTION,
                   help="caption for all DL3DV samples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_videos", type=int, default=-1,
                   help="limit number of videos/scenes (for smoke tests)")
    p.add_argument("--procs_per_gpu", type=int, default=1,
                   help="number of encoding processes sharing each GPU")
    return p.parse_args()


def estimate_bytes_per_sample(n_latent):
    return (n_latent * LATENT_C * LATENT_H * LATENT_W * 2   # latents fp16
            + 4 * 4 + n_latent * 7 * 4 + 8 + 4000)          # intrinsics/poses/length/prompt


def main():
    args = parse_args()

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

    # ---- enumerate units (video for sekai, scene for dl3dv)
    if args.dataset == "sekai":
        stems = sorted({os.path.splitext(f)[0]
                        for f in os.listdir(args.data_dir)
                        if f.endswith(".mp4") and os.path.exists(
                            os.path.join(args.data_dir,
                                         os.path.splitext(f)[0] + ".npz"))})
        captions = read_captions(args.csv_path)
    else:
        stems = iter_scenes(args.data_dir)  # (scene_dir, transforms_path)
        captions = {}
    if args.max_videos > 0:
        stems = stems[:args.max_videos]
    if global_rank == 0:
        print(f"Found {len(stems)} {args.dataset} units in {args.data_dir}")

    # ---- build job list
    job_list = []
    for unit in stems:
        if args.dataset == "sekai":
            stem = unit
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
            dec_idx = _decimation_indices(nf, args.target_frames)
            n_latent = math.ceil(len(dec_idx) / LATENT_FRAME_STRIDE)
            if n_latent < args.min_latents:
                continue
            cap_txt = captions.get(stem, "") or DEFAULT_SEKAI_CAPTION
            job_list.append(("sekai", vp, npz, dec_idx, n_latent, cap_txt, None))
        else:
            scene_dir, transforms_path = unit
            meta = json.load(open(transforms_path, encoding="utf-8"))
            nf = len(meta["frames"])
            n_latent = math.ceil(nf / LATENT_FRAME_STRIDE)
            if n_latent < args.min_latents:
                continue
            job_list.append(("dl3dv", scene_dir, None, None, n_latent,
                             args.caption, meta))

    if global_rank == 0:
        print(f"Total jobs: {len(job_list)}")
    if len(job_list) == 0:
        print("No valid units. Exiting.")
        return

    # shard across ranks
    if world_size > 1:
        per_gpu = (len(job_list) + world_size - 1) // world_size
        shard = job_list[global_rank * per_gpu:(global_rank + 1) * per_gpu]
    else:
        shard = job_list
    print(f"GPU{local_rank}: {len(shard)} jobs")

    vae = WanVAE(args.vae_path, device)

    os.makedirs(args.output_dir, exist_ok=True)
    rank_dir = os.path.join(args.output_dir, f".rank_{global_rank}")
    os.makedirs(rank_dir, exist_ok=True)
    max_nlat = max(j[4] for j in shard) if shard else args.target_frames // 4
    rank_map = int(len(shard) * estimate_bytes_per_sample(max_nlat) * 1.3) + 100_000_000
    rank_env = lmdb.open(rank_dir, map_size=rank_map, subdir=True)

    count = 0
    errors = 0
    first_shape = None
    t0 = time.time()

    pbar = tqdm(shard, desc=f"GPU{local_rank}", disable=(global_rank != 0),
                dynamic_ncols=True)
    for (kind, path_or_dir, npz_path, dec_idx, n_latent, caption, meta) in pbar:
        try:
            if kind == "sekai":
                tensor = load_sekai_frames(path_or_dir, dec_idx,
                                           args.target_h, args.target_w)
                intrinsics, poses = camera_sekai_long(npz_path, dec_idx, n_latent)
            else:
                tensor = load_dl3dv_frames(path_or_dir, meta["frames"],
                                           args.target_h, args.target_w)
                intrinsics, poses = camera_dl3dv_long(meta, n_latent)
            if tensor is None:
                errors += 1; continue
            pixel = tensor.unsqueeze(0).to(device)
            del tensor; tensor = None
            latent_np = vae.encode(pixel).cpu().numpy()[0]
            del pixel; pixel = None
        except Exception as e:
            print(f"Error {path_or_dir}: {e}")
            errors += 1; continue
        finally:
            torch.cuda.empty_cache()

        n_latent_actual = latent_np.shape[0]
        if n_latent_actual != n_latent:
            # VAE may drop the tail frames due to its 1+4k temporal chunking; trust
            # the actual latent count and re-sample poses to match.
            poses = poses[:n_latent_actual]

        length_arr = np.array([n_latent_actual], dtype=np.int32)
        with rank_env.begin(write=True) as txn:
            txn.put(f"latents_{count}_data".encode(), latent_np.tobytes())
            txn.put(f"prompts_{count}_data".encode(), caption.encode())
            txn.put(f"intrinsics_{count}_data".encode(), intrinsics.tobytes())
            txn.put(f"poses_{count}_data".encode(), poses.tobytes())
            txn.put(f"lengths_{count}_data".encode(), length_arr.tobytes())

        if first_shape is None:
            first_shape = (latent_np.shape, intrinsics.shape, poses.shape)
        if count == 0 and local_rank == 0:
            print(f"\nFirst sample: latent={latent_np.shape} "
                  f"intrinsics={intrinsics} poses={poses.shape}")

        del latent_np, intrinsics, poses
        count += 1
        elapsed = time.time() - t0
        speed = count / elapsed if elapsed > 0 else 0
        pbar.set_postfix(ok=count, err=errors, speed=f"{speed:.1f}it/s")

    with rank_env.begin(write=True) as txn:
        txn.put(b"__count__", str(count).encode())
        if first_shape:
            lat_spatial = first_shape[0][1:]  # (C, H, W)
            txn.put(b"__lat_shape__",
                    f"{lat_spatial[0]} {lat_spatial[1]} {lat_spatial[2]}".encode())
            txn.put(b"__intr_shape__",
                    " ".join(map(str, first_shape[1])).encode())
            txn.put(b"__poses_shape__",
                    f"{first_shape[2][1]}".encode())
            txn.put(b"__lengths_shape__", b"1")
    rank_env.sync(); rank_env.close()
    print(f"GPU{local_rank}: {count} OK, {errors} errors, "
          f"{time.time() - t0:.0f}s elapsed")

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
            max_nlat = max(j[4] for j in job_list)
            fmap = int(total * estimate_bytes_per_sample(max_nlat) * 1.3) + 1_000_000_000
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
                        ln = rtxn.get(f"lengths_{j}_data".encode())
                        with env.begin(write=True) as wtxn:
                            wtxn.put(f"latents_{gi}_data".encode(), lat)
                            wtxn.put(f"prompts_{gi}_data".encode(), cap_)
                            wtxn.put(f"intrinsics_{gi}_data".encode(), intr)
                            wtxn.put(f"poses_{gi}_data".encode(), pos)
                            wtxn.put(f"lengths_{gi}_data".encode(), ln)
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
                txn.put(b"lengths_shape", f"{total} 1".encode())
            env.sync(); env.close()
            print(f"Done! {total} samples -> {final_dir}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
