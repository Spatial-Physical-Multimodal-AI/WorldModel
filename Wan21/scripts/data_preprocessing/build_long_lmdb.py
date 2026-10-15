#!/usr/bin/env python3
"""Build variable-length Stage 2 trajectory LMDBs for complementary memory.

Stage 1 stores short 20-latent clips; Stage 2 splits longer trajectories into
continuous windows up to the configured horizon. Sampling Sekai at 16 FPS produces
at most 493 video frames / 124 latents per window by default, without time-stretching.
Wan's exact relation is F_video = 4 * F_latent - 3. DL3DV keeps image order and is
explicitly marked as having no known source frame rate.

Output schema (``wan_utils/dataset.py::CameraMemoryLMDBDataset``):

    latents    -- per-row (F_i, 16, 60, 104) float16   variable-length full trajectory
    prompts    -- per-row str
    intrinsics -- per-row (4,) float32                  [fx, fy, cx, cy] normalized
    poses      -- per-row (F_i, 7) float32              [tx,ty,tz, qx,qy,qz,qw] w2c
    lengths    -- per-row (1,) int32                    = [F_i]
    temporal   -- per-row JSON                         FPS, frame indices, sampling mode

Because ``F_i`` varies per sample (Sekai 124 by default; DL3DV may be shorter), the ``latents_shape`` /
``poses_shape`` metadata keys store only the fixed dims ``(N, C, H, W)`` / ``(N, 7)``
and the per-frame length is recovered from the ``lengths`` row.

Camera convention is identical to the Stage 1 builders (OpenCV w2c, normalized
intrinsics); ``build_viewmats_and_Ks`` does the first-frame alignment and unit-scale
normalization at load time.

Usage:
    DATASETS=sekai bash Wan21/scripts/data_preprocessing/run_stage2_preprocessing.sh
"""

import argparse, json, os, time
import numpy as np, torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from lmdb_utils import finish_build, open_rank_lmdb, write_record
from preprocessing_utils import (
    InvalidSampleError, intrinsics_from_transforms, iter_scenes, load_image_indices,
    load_sekai_camera, load_transforms, load_video_indices, read_captions,
    report_skip, validate_args, validate_encoded_sample, validate_indices,
    validate_transforms, video_frame_metadata,
)
from wan_utils.stage2_data import (
    data_requirements, fixed_fps_indices, training_resolution, validate_temporal_metadata,
)

# Wan VAE import (bypass wan/__init__ to avoid diffusers->torchao chain)
import importlib.util as _ilu
_vae_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "wan", "modules", "vae.py")
_spec = _ilu.spec_from_file_location("wan_vae", _vae_path)
_vae_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
_video_vae = _vae_mod._video_vae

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
def _decimation_indices(nf, target_frames, source_fps, target_fps):
    """Sample a real-time prefix, never stretch a short video or accelerate a long one."""
    try:
        return fixed_fps_indices(nf, target_frames, source_fps, target_fps)
    except ValueError as exc:
        raise InvalidSampleError(str(exc)) from exc


def _trajectory_windows(indices, target_frames):
    valid = 1 + 4 * ((len(indices) - 1) // 4)
    indices = indices[:valid]
    size = 1 + 4 * ((target_frames - 1) // 4)
    if len(indices) <= size:
        return [indices]
    starts = list(range(0, len(indices) - size + 1, size - 1))
    tail = len(indices) - size
    if starts[-1] != tail:
        starts.append(tail)
    return [indices[start:start + size] for start in starts]


def load_sekai_frames(video_path, dec_idx, target_h=480, target_w=832):
    """Load the *decimated* sekai frames -> [C, F, H, W] in [-1, 1]."""
    return load_video_indices(video_path, dec_idx, target_h, target_w)


def camera_sekai_long(npz_path, dec_idx, n_latent):
    """intrinsics (4,) + poses (n_latent, 7) for a decimated sekai video."""
    intrinsics, E = load_sekai_camera(npz_path, dec_idx)
    latent_indices = validate_indices(np.arange(n_latent) * LATENT_FRAME_STRIDE,
                                      len(dec_idx))
    poses = np.zeros((n_latent, 7), dtype=np.float32)
    for i, index in enumerate(latent_indices):
        fi = int(dec_idx[index])
        M = E[fi]
        R = M[:3, :3]
        t = M[:3, 3]
        poses[i, :3] = t
        poses[i, 3:] = Rotation.from_matrix(R).as_quat()
    return intrinsics, poses


# ---------------------------------------------------------------- dl3dv utils
def load_dl3dv_frames(scene_dir, frames_meta, target_h=480, target_w=832):
    """Load the *entire* DL3DV scene -> [C, F, H, W] in [-1, 1]."""
    return load_image_indices(scene_dir, frames_meta, np.arange(len(frames_meta)),
                              target_h, target_w)


def camera_dl3dv_long(meta, n_latent):
    intrinsics = intrinsics_from_transforms(meta)
    frames_meta = meta["frames"]
    indices = validate_indices(np.arange(n_latent) * LATENT_FRAME_STRIDE, len(frames_meta))
    poses = np.zeros((n_latent, 7), dtype=np.float32)
    for i, fi in enumerate(indices):
        c2w = validate_transforms(frames_meta[fi]["transform_matrix"], f"frame {fi}")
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
                   default="checkpoints/pretrained/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    p.add_argument("--target_h", type=int)
    p.add_argument("--target_w", type=int)
    p.add_argument("--training_config", help="derive FPS, maximum duration and replay minimum from training")
    p.add_argument("--target_fps", type=float, help="constant video sampling FPS (default: 16)")
    p.add_argument("--target_frames", type=int,
                   help="video frames per trajectory window; default 493 or derived from the training horizon")
    p.add_argument("--min_latents", type=int,
                   help="minimum trajectory length; default 32 or derived from the replay budget")
    p.add_argument("--caption", default=DEFAULT_DL3DV_CAPTION,
                   help="caption for all DL3DV samples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_videos", type=int, default=0,
                   help="limit videos/scenes; 0 processes all available inputs")
    p.add_argument("--procs_per_gpu", type=int, default=1,
                   help="number of encoding processes sharing each GPU")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacement of an existing dataset LMDB after a successful build")
    args = p.parse_args()
    try:
        config = OmegaConf.load(args.training_config) if args.training_config else None
        fps, minimum, target = data_requirements(config) if config is not None else (16.0, 32, 493)
        height, width = training_resolution(config) if config is not None else (480, 832)
    except ValueError as exc:
        p.error(str(exc))
    args.target_fps = fps if args.target_fps is None else args.target_fps
    args.min_latents = minimum if args.min_latents is None else args.min_latents
    args.target_frames = target if args.target_frames is None else args.target_frames
    args.target_h = height if args.target_h is None else args.target_h
    args.target_w = width if args.target_w is None else args.target_w
    validate_args(p, args)
    if config is not None and (args.target_h != height or args.target_w != width):
        p.error(f"preprocessing resolution must match training: {height}x{width}")
    if os.path.exists(os.path.join(args.output_dir, "data")) and not args.overwrite:
        p.error("dataset LMDB already exists; pass --overwrite to rebuild it")
    if not np.isfinite(args.target_fps) or args.target_fps <= 0:
        p.error("target_fps must be finite and positive")
    if args.training_config and (args.target_fps != fps or args.min_latents < minimum
                                 or args.target_frames < target):
        p.error("preprocessing FPS/minimum/maximum frames cannot undercut the training configuration")
    if args.min_latents < 28:
        p.error("min_latents must be at least 28 (20 memory + 4 prediction + 4 sampling margin)")
    if (args.target_frames + 3) // 4 < args.min_latents:
        p.error("target_frames is too small for min_latents")
    if args.max_videos < 0:
        p.error("max_videos must be nonnegative (0 means all)")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size % args.procs_per_gpu:
        p.error("WORLD_SIZE must be divisible by procs_per_gpu")
    return args


def estimate_bytes_per_sample(n_latent):
    return (n_latent * LATENT_C * LATENT_H * LATENT_W * 2   # latents fp16
            + 4 * 4 + n_latent * 7 * 4 + 8 + 4000)          # intrinsics/poses/length/prompt


def main():
    args = parse_args()
    if os.path.realpath(args.output_dir) == os.path.realpath(args.data_dir):
        raise ValueError("output_dir must be separate from the raw dataset directory")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    procs_per_gpu = max(1, args.procs_per_gpu)
    num_gpus = max(1, world_size // procs_per_gpu) if world_size > 1 else 1
    device_idx = local_rank % num_gpus
    global_rank = int(os.environ.get("RANK", 0)) if world_size > 1 else 0
    device = torch.device(f"cuda:{device_idx}")

    # ---- enumerate units (video for sekai, scene for dl3dv)
    if args.dataset == "sekai":
        stems = sorted({os.path.splitext(f)[0]
                        for f in os.listdir(args.data_dir)
                        if f.endswith(".mp4")})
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
    skipped = 0
    for unit in stems:
        source = os.path.join(args.data_dir, unit + ".mp4") if args.dataset == "sekai" else unit[1]
        try:
            if args.dataset == "sekai":
                npz = os.path.join(args.data_dir, unit + ".npz")
                if not os.path.isfile(npz):
                    raise InvalidSampleError(f"missing camera NPZ: {npz}")
                nf, source_fps = video_frame_metadata(source)
                indices = _decimation_indices(nf, nf, source_fps, args.target_fps)
                cap_txt = captions.get(unit, "") or DEFAULT_SEKAI_CAPTION
            else:
                scene_dir, transforms_path = unit
                meta = load_transforms(transforms_path)
                nf, source_fps = len(meta["frames"]), None
                indices = np.arange(nf)
            windows = _trajectory_windows(indices, args.target_frames)
            for dec_idx in windows:
                n_latent = (len(dec_idx) + 3) // 4
                if n_latent < args.min_latents:
                    raise InvalidSampleError(f"trajectory too short: {n_latent} < {args.min_latents} latents")
                if args.dataset == "sekai":
                    job = ("sekai", source, npz, dec_idx, n_latent, cap_txt, None)
                else:
                    window_meta = {**meta, "frames": [meta["frames"][index] for index in dec_idx]}
                    job = ("dl3dv", scene_dir, None, None, n_latent, args.caption, window_meta)
                timing = {
                    "version": 1, "sampling": "fixed_fps" if args.dataset == "sekai" else "ordered_images",
                    "source_id": f"{args.dataset}/{os.path.relpath(source, args.data_dir)}",
                    "source_frames": nf, "source_fps": source_fps, "target_fps": args.target_fps,
                    "video_frames": len(dec_idx), "source_start_frame": int(dec_idx[0]),
                    "source_end_frame": int(dec_idx[-1]),
                }
                job_list.append((*job, json.dumps(timing).encode()))
        except InvalidSampleError as exc:
            skipped += 1
            if global_rank == 0:
                report_skip(source, exc)

    if global_rank == 0:
        print(f"Total jobs: {len(job_list)}; skipped during discovery: {skipped}")
    if len(job_list) == 0:
        raise RuntimeError("No valid units; check input files and minimum trajectory length")

    # shard across ranks
    if world_size > 1:
        per_gpu = (len(job_list) + world_size - 1) // world_size
        shard = job_list[global_rank * per_gpu:(global_rank + 1) * per_gpu]
    else:
        shard = job_list
    print(f"GPU{local_rank}: {len(shard)} jobs")

    if world_size > 1:
        import torch.distributed as dist, datetime
        torch.cuda.set_device(device_idx)
        backend = "gloo" if procs_per_gpu > 1 else "nccl"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=4))

    vae = WanVAE(args.vae_path, device) if shard else None

    max_nlat = max(j[4] for j in shard) if shard else args.target_frames // 4
    rank_map = int(len(shard) * estimate_bytes_per_sample(max_nlat) * 1.3) + 100_000_000
    rank_env = open_rank_lmdb(args.output_dir, global_rank, rank_map)

    count = 0
    errors = 0
    first_shape = None
    t0 = time.time()

    pbar = tqdm(shard, desc=f"GPU{local_rank}", disable=(global_rank != 0),
                dynamic_ncols=True)
    for (kind, path_or_dir, npz_path, dec_idx, n_latent, caption, meta, timing) in pbar:
        tensor = pixel = None
        try:
            if kind == "sekai":
                tensor = load_sekai_frames(path_or_dir, dec_idx,
                                           args.target_h, args.target_w)
                intrinsics, poses = camera_sekai_long(npz_path, dec_idx, n_latent)
            else:
                tensor = load_dl3dv_frames(path_or_dir, meta["frames"],
                                           args.target_h, args.target_w)
                intrinsics, poses = camera_dl3dv_long(meta, n_latent)
            pixel = tensor.unsqueeze(0).to(device)
            del tensor; tensor = None
            latent_np = vae.encode(pixel).cpu().numpy()[0]
            del pixel; pixel = None
            validate_encoded_sample(latent_np, intrinsics, poses, args.target_h,
                                    args.target_w, min_latents=args.min_latents,
                                    expected_latents=n_latent)
            validate_temporal_metadata(timing, latent_np.shape[0])
        except InvalidSampleError as e:
            report_skip(path_or_dir, e)
            errors += 1; continue
        finally:
            del tensor, pixel
            torch.cuda.empty_cache()

        n_latent_actual = latent_np.shape[0]
        length_arr = np.array([n_latent_actual], dtype=np.int32)
        write_record(rank_env, {
            f"latents_{count}_data".encode(): latent_np.tobytes(),
            f"prompts_{count}_data".encode(): caption.encode(),
            f"intrinsics_{count}_data".encode(): intrinsics.tobytes(),
            f"poses_{count}_data".encode(): poses.tobytes(),
            f"lengths_{count}_data".encode(): length_arr.tobytes(),
            f"temporal_{count}_data".encode(): timing,
        })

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

    metadata = {b"__count__": str(count).encode()}
    if first_shape:
        metadata.update({
            b"__lat_shape__": " ".join(map(str, first_shape[0][1:])).encode(),
            b"__intr_shape__": " ".join(map(str, first_shape[1])).encode(),
            b"__poses_shape__": str(first_shape[2][1]).encode(),
            b"__lengths_shape__": b"1",
            b"__temporal_schema__": b"1",
        })
    write_record(rank_env, metadata)
    rank_env.sync(); rank_env.close()
    print(f"GPU{local_rank}: {count} OK, {errors} errors, "
          f"{time.time() - t0:.0f}s elapsed")

    finish_build(args.output_dir, world_size, global_rank)


if __name__ == "__main__":
    main()
