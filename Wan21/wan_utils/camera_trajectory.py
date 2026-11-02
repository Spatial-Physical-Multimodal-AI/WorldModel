"""Camera trajectory generators for inference evaluation.

All poses are w2c (world-to-camera) OpenCV convention, matching the training
pipeline (build_worldplaygen_lmdb.py: c2w -> w2c via np.linalg.inv).

Trajectory string format (each step = 0.08 unit translation or 9° rotation):
  w*N  -- move forward  (+Z in camera local frame)
  s*N  -- move backward (-Z)
  a*N  -- move left     (-X)
  d*N  -- move right    (+X)
  u*N  -- move up       (-Y, OpenCV Y-down)
  dn*N -- move down     (+Y)
  j*N  -- yaw left      (rotate around Y, negative)
  l*N  -- yaw right     (rotate around Y, positive)
  i*N  -- pitch up      (rotate around X, positive)
  k*N  -- pitch down    (rotate around X, negative)

Example: "w*19" -> 20-frame forward dolly (1 identity + 19 steps).
Chain segments: "w*10,d*9", "w*9,j*10"
"""

import re
from pathlib import Path
import numpy as np
import torch

_STEP = 0.08
_ROT_STEP = np.radians(9.0)


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# Direction -> per-step motion dict (same convention as HY-WorldPlay)
_MOTIONS = {
    "w":  {"forward":  _STEP},
    "s":  {"forward": -_STEP},
    "d":  {"right":    _STEP},
    "a":  {"right":   -_STEP},
    "u":  {"up":       _STEP},
    "dn": {"up":      -_STEP},
    "j":  {"yaw":     -_ROT_STEP},   # yaw left
    "l":  {"yaw":      _ROT_STEP},   # yaw right
    "i":  {"pitch":    _ROT_STEP},   # pitch up
    "k":  {"pitch":   -_ROT_STEP},   # pitch down
}


def _generate_c2w_trajectory(motions):
    """Build c2w 4x4 matrices from motion dicts.

    Exact equivalent of HY-WorldPlay/hyvideo/generate_custom_trajectory.py
    to ensure poses match the training pipeline.
    """
    T = np.eye(4)
    poses = [T.copy()]
    for move in motions:
        if "yaw" in move:
            T[:3, :3] = T[:3, :3] @ _rot_y(move["yaw"])
        if "pitch" in move:
            T[:3, :3] = T[:3, :3] @ _rot_x(move["pitch"])
        forward = move.get("forward", 0.0)
        if forward:
            T[:3, 3] += T[:3, :3] @ np.array([0, 0, forward])
        right = move.get("right", 0.0)
        if right:
            T[:3, 3] += T[:3, :3] @ np.array([right, 0, 0])
        up = move.get("up", 0.0)
        if up:
            # up in camera frame = -Y (OpenCV Y-down)
            T[:3, 3] += T[:3, :3] @ np.array([0, -up, 0])
        poses.append(T.copy())
    return poses


def parse_trajectory(traj_str: str) -> np.ndarray:
    """Parse trajectory string into (T, 4, 4) w2c viewmats.

    Builds c2w via _generate_c2w_trajectory (matching training pipeline),
    then inverts to w2c via np.linalg.inv. First frame is always identity.
    """
    segments = traj_str.strip().split(",")
    motions = []
    for seg in segments:
        seg = seg.strip()
        m = re.fullmatch(r"([a-z]+)\*(\d+)", seg)
        if m is None:
            raise ValueError(f"Cannot parse trajectory segment: '{seg}'. Expected 'w*19'.")
        key, n = m.group(1), int(m.group(2))
        if key not in _MOTIONS:
            raise ValueError(f"Unknown direction '{key}'. Valid: {list(_MOTIONS.keys())}")
        motions.extend([_MOTIONS[key]] * n)

    c2w_list = _generate_c2w_trajectory(motions)
    T = len(c2w_list)
    viewmats = np.zeros((T, 4, 4), dtype=np.float32)
    for i, c2w in enumerate(c2w_list):
        viewmats[i] = np.linalg.inv(c2w)
    return viewmats


def normalize_viewmats(viewmats: np.ndarray) -> np.ndarray:
    """Share Stage1/Stage2 first-camera alignment and unit displacement."""
    viewmats = np.asarray(viewmats, dtype=np.float32)
    if (viewmats.ndim != 3 or viewmats.shape[1:] != (4, 4)
            or len(viewmats) == 0 or not np.isfinite(viewmats).all()):
        raise ValueError("camera trajectory must be a finite non-empty (T,4,4) array")
    return normalize_viewmats_tensor(torch.from_numpy(viewmats.copy())[None])[0].numpy()


def normalize_viewmats_tensor(viewmats: torch.Tensor, reference_frames=None) -> torch.Tensor:
    """Align rigid cameras without mixing translation into rotation through a 4x4 inverse."""
    if viewmats.ndim != 4 or viewmats.shape[-2:] != (4, 4) or viewmats.shape[1] == 0:
        raise ValueError("camera windows must have shape (B,T,4,4) with T > 0")
    matrices = viewmats.double()
    if not torch.isfinite(matrices).all():
        raise ValueError("camera windows must be finite")
    bottom = matrices.new_tensor([0, 0, 0, 1])
    if not torch.allclose(matrices[..., 3, :], bottom.expand_as(matrices[..., 3, :]),
                          atol=1e-6, rtol=0):
        raise ValueError("camera windows must contain homogeneous rigid transforms")
    rotation = matrices[..., :3, :3]
    # Invert only the 3x3 rotation, never the translation-bearing 4x4 matrix.
    # Deltas keep identical poses exactly static despite rounded input rotations.
    rotation_delta = (rotation - rotation[:, :1]) @ torch.linalg.inv(rotation[:, :1])
    relative_rotation = torch.eye(3, device=matrices.device, dtype=torch.float64) + rotation_delta
    translation = (matrices[..., :3, 3] - matrices[:, :1, :3, 3]
                   - (rotation_delta @ matrices[:, :1, :3, 3, None]).squeeze(-1))
    aligned = torch.eye(4, device=matrices.device, dtype=torch.float64).expand_as(matrices).clone()
    aligned[..., :3, :3] = relative_rotation
    # The reference camera is exactly identity, even after finite-precision cancellation.
    aligned[:, 0, :3, :3] = torch.eye(3, device=matrices.device, dtype=torch.float64)
    translation[:, 0] = 0
    if reference_frames is not None and (
            type(reference_frames) is not int or not 1 <= reference_frames <= viewmats.shape[1]):
        raise ValueError("reference_frames must select a nonempty causal camera prefix")
    reference = translation if reference_frames is None else translation[:, :reference_frames]
    scale = torch.linalg.vector_norm(reference, dim=-1).amax(dim=1)[:, None, None]
    aligned[:, :, :3, 3] = torch.where(
        scale > 1e-6, translation / scale.clamp_min(1e-6), translation)
    normalized = aligned.float()
    if not torch.isfinite(normalized).all():
        raise ValueError("normalized camera window is outside the finite FP32 range")
    return normalized


def load_stage2_npz_viewmats(npz_path, num_latents, video_fps, source_fps=None, start_frame=0):
    """Use the preprocessing time grid instead of speeding the whole NPZ into one output."""
    from wan_utils.stage2_data import fixed_fps_indices

    if type(num_latents) is not int or num_latents < 1 or type(start_frame) is not int or start_frame < 0:
        raise ValueError("num_latents must be positive and start_frame must be nonnegative integers")
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as data:
        extrinsic = np.asarray(data["extrinsic"], dtype=np.float32)
    if (extrinsic.ndim != 3 or extrinsic.shape[1:] != (4, 4)
            or not np.isfinite(extrinsic).all()):
        raise ValueError("camera NPZ must contain finite (T,4,4) extrinsic matrices")
    if source_fps is None:
        import av

        video_path = path.with_suffix(".mp4")
        if not video_path.is_file():
            raise ValueError("camera NPZ has no paired MP4; specify --trajectory_source_fps explicitly")
        with av.open(str(video_path)) as container:
            rate = container.streams.video[0].average_rate
            if rate is None:
                raise ValueError("paired MP4 has no valid average frame rate")
            source_fps = float(rate)
    video_frames = 4 * num_latents - 3
    indices = fixed_fps_indices(len(extrinsic) - start_frame, video_frames, source_fps, video_fps)
    if len(indices) != video_frames:
        raise ValueError("camera NPZ is too short for the requested output duration; do not repeat poses")
    return extrinsic[start_frame + indices[::4]]


def make_camera_tensors(traj_str: str,
                        fx: float = 0.5050505, fy: float = 0.89786756,
                        cx: float = 0.5, cy: float = 0.5,
                        device="cpu", dtype=torch.float32):
    """Build (1, T, 4, 4) viewmats and (1, T, 3, 3) Ks tensors.

    Args:
        traj_str: trajectory string, e.g. "w*19"
        fx, fy, cx, cy: normalized intrinsics
            (defaults match WorldPlayGen: 1920x1080, f~969.7)

    Returns:
        viewmats: (1, T, 4, 4) w2c matrices
        Ks:       (1, T, 3, 3)
    """
    viewmats_np = parse_trajectory(traj_str)
    T = len(viewmats_np)

    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)
    Ks_np = np.tile(K, (T, 1, 1))

    viewmats = torch.tensor(viewmats_np, dtype=dtype, device=device).unsqueeze(0)
    Ks = torch.tensor(Ks_np, dtype=dtype, device=device).unsqueeze(0)
    return viewmats, Ks
