"""FOV + temporal dual-recall memory selection (Stage 2 long-horizon causal model).

Ported from HY-WorldPlay's ``ar_camera_hunyuan_w_mem_dataset.py`` and adapted to
minWM's camera convention, following the WorldPlay paper's memory formulation:

  * **temporal memory**  — the most recent ``temporal_context_size`` latent frames
    preceding the current chunk (short-term smoothness).
  * **spatial memory**   — non-adjacent 4-frame chunks whose camera FOV most overlaps
    the current chunk's FOV (long-term place revisiting), always anchored on the first
    chunk ``[0, 1, 2, 3]``.
  * **current chunk**    — the ``pred_latent_size`` latent frames being predicted.

The selection runs per-sample inside the DataLoader workers (CPU, NumPy), producing a
fixed-size window so the batch can be stacked regardless of the underlying sequence
length (sekai 60s vs DL3DV shorter scenes).

Camera convention: input ``w2c`` matrices are the *scale-normalized, first-frame-aligned*
world-to-camera (OpenCV, camera looks down +z) viewmats produced by
``wan_utils.dataset.build_viewmats_and_Ks``.  Because those poses are scale-normalized
(max translation displacement -> 1.0), the Monte-Carlo FOV overlap reduces to a pure
angular overlap (the hard 8m distance gate is a no-op at unit scale).  This makes the
selection scale-invariant, which is exactly what we want across sekai / DL3DV.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Monte-Carlo FOV sampling helpers
# --------------------------------------------------------------------------- #
def generate_points_in_sphere(n_points: int, radius: float,
                              rng: Optional[np.random.RandomState] = None) -> np.ndarray:
    """Uniformly sample ``n_points`` inside a sphere of ``radius`` -> (n_points, 3)."""
    if rng is None:
        rng = np.random.RandomState(0)
    samples_r = rng.rand(n_points)
    samples_phi = rng.rand(n_points)
    samples_u = rng.rand(n_points)

    r = radius * np.power(samples_r, 1.0 / 3.0)
    phi = 2.0 * math.pi * samples_phi
    theta = np.arccos(1.0 - 2.0 * samples_u)

    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.stack([x, y, z], axis=1)


def rotation_matrix_to_angles(R: np.ndarray) -> tuple:
    """Pitch/yaw (degrees) of a (3, 3) w2c rotation.

    ``R_c2w = R.T``, forward vector = third column of c2w (camera +z axis, OpenCV).
    """
    R_c2w = R.T
    fwd = R_c2w[:, 2]
    x, y, z = fwd[0], fwd[1], fwd[2]
    yaw_deg = math.atan2(x, z) * (180.0 / math.pi)
    pitch_deg = math.atan2(y, math.sqrt(x * x + z * z)) * (180.0 / math.pi)
    return pitch_deg, yaw_deg


def is_inside_fov_3d_hv(points: np.ndarray, center: np.ndarray,
                        center_pitch: float, center_yaw: float,
                        fov_half_h: float, fov_half_v: float) -> np.ndarray:
    """Boolean mask of ``points`` (N, 3) inside the angular FOV of ``center`` (3,)."""
    vectors = points - center[None, :]
    x = vectors[:, 0]
    y = vectors[:, 1]
    z = vectors[:, 2]

    azimuth = np.arctan2(x, z) * (180.0 / math.pi)
    elevation = np.arctan2(y, np.sqrt(x * x + z * z)) * (180.0 / math.pi)

    diff_azimuth = np.remainder(azimuth - center_yaw + 180.0, 360.0) - 180.0
    diff_elevation = np.remainder(elevation - center_pitch + 180.0, 360.0) - 180.0

    in_h = np.abs(diff_azimuth) < fov_half_h
    in_v = np.abs(diff_elevation) < fov_half_v
    return in_h & in_v


def calculate_fov_overlap_similarity(
        w2c_curr: np.ndarray,
        w2c_hist: np.ndarray,
        points_local: np.ndarray,
        fov_h_deg: float = 60.0,
        fov_v_deg: float = 35.0,
        distance_radius: Optional[float] = None,
) -> float:
    """FOV-overlap similarity between two w2c poses via Monte-Carlo sampling.

    similarity = |curr_FOV ^ hist_FOV| / |curr_FOV|.

    ``distance_radius`` optionally gates the histogram on points within that distance of
    the historical camera.  With minWM's scale-normalized poses it should be left ``None``
    (pure angular overlap).
    """
    c2w_curr = np.linalg.inv(w2c_curr)
    c2w_hist = np.linalg.inv(w2c_hist)
    C_inv = w2c_curr

    # Express both poses in the current camera's local frame.
    w2c_curr = np.linalg.inv(C_inv @ c2w_curr)
    w2c_hist = np.linalg.inv(C_inv @ c2w_hist)

    R_curr, t_curr = w2c_curr[:3, :3], w2c_curr[:3, 3]
    R_hist, t_hist = w2c_hist[:3, :3], w2c_hist[:3, 3]
    P_w_curr = -R_curr.T @ t_curr
    P_w_hist = -R_hist.T @ t_hist

    pitch_curr, yaw_curr = rotation_matrix_to_angles(R_curr)
    pitch_hist, yaw_hist = rotation_matrix_to_angles(R_hist)

    fov_half_h = fov_h_deg / 2.0
    fov_half_v = fov_v_deg / 2.0

    points_world = points_local + P_w_curr[None, :]

    in_fov_curr = is_inside_fov_3d_hv(
        points_world, P_w_curr, pitch_curr, yaw_curr, fov_half_h, fov_half_v)
    in_fov_hist = is_inside_fov_3d_hv(
        points_world, P_w_hist, pitch_hist, yaw_hist, fov_half_h, fov_half_v)

    if distance_radius is not None:
        dist = np.linalg.norm(points_world - P_w_hist[None, :], axis=1)
        in_fov_hist = in_fov_hist & (dist < distance_radius)

    overlap = np.logical_and(in_fov_curr, in_fov_hist).sum()
    curr_count = in_fov_curr.sum()
    if curr_count == 0:
        return 0.0
    return float(overlap / curr_count)


# --------------------------------------------------------------------------- #
# Dual-recall memory selection
# --------------------------------------------------------------------------- #
def select_aligned_memory_frames(
        w2c_list: np.ndarray,
        current_frame_idx: int,
        memory_frames: int = 20,
        temporal_context_size: int = 12,
        pred_latent_size: int = 4,
        points_local: Optional[np.ndarray] = None,
        fov_h_deg: float = 60.0,
        fov_v_deg: float = 35.0,
        distance_radius: Optional[float] = None,
) -> List[int]:
    """Select memory + temporal-context latent frames for ``current_frame_idx``.

    Returns a **sorted** list of latent-frame indices (NOT including the current chunk).
    """
    num_total_frames = len(w2c_list)
    if current_frame_idx <= memory_frames:
        return list(range(0, current_frame_idx))
    if current_frame_idx >= num_total_frames or current_frame_idx < 3:
        # Degenerate: nothing to recall from, fall back to all preceding frames.
        return list(range(0, min(current_frame_idx, num_total_frames)))

    # Temporal context: the most recent `temporal_context_size` frames.
    start_context_idx = max(0, current_frame_idx - temporal_context_size)
    context_frames_indices = list(range(start_context_idx, current_frame_idx))

    # Current query clip (for FOV overlap measurement).
    query_end = min(current_frame_idx + pred_latent_size, num_total_frames)
    query_clip_indices = list(range(current_frame_idx, query_end))

    # Historical 4-frame chunks (candidates for spatial memory).  Exclude the temporal
    # context window so spatial memory is genuinely non-adjacent.
    historical_clip_indices = list(
        range(4, max(4, current_frame_idx - temporal_context_size), 4))

    memory_frames_indices = [0, 1, 2, 3]          # anchor: first chunk
    spatial_budget = memory_frames - temporal_context_size

    candidate_distances = []
    for hist_idx in historical_clip_indices:
        if hist_idx + 2 >= num_total_frames:
            continue
        hist_w2c_1 = w2c_list[hist_idx]
        hist_w2c_2 = w2c_list[hist_idx + 2]
        total_dist = 0.0
        for query_idx in query_clip_indices:
            d1 = 1.0 - calculate_fov_overlap_similarity(
                w2c_list[query_idx], hist_w2c_1, points_local,
                fov_h_deg, fov_v_deg, distance_radius)
            d2 = 1.0 - calculate_fov_overlap_similarity(
                w2c_list[query_idx], hist_w2c_2, points_local,
                fov_h_deg, fov_v_deg, distance_radius)
            total_dist += (d1 + d2) / 2.0
        candidate_distances.append((hist_idx, total_dist / len(query_clip_indices)))

    candidate_distances.sort(key=lambda x: x[1])

    for start_idx, _ in candidate_distances:
        if len(memory_frames_indices) >= spatial_budget:
            break
        if start_idx not in memory_frames_indices:
            memory_frames_indices.extend(range(start_idx, start_idx + 4))

    selected = set(context_frames_indices)
    selected.update(memory_frames_indices)
    return sorted(selected)


def select_memory_window(
        w2c_list: np.ndarray,
        current_frame_idx: int,
        memory_frames: int = 20,
        temporal_context_size: int = 12,
        pred_latent_size: int = 4,
        points_local: Optional[np.ndarray] = None,
        fov_h_deg: float = 60.0,
        fov_v_deg: float = 35.0,
        distance_radius: Optional[float] = None,
) -> List[int]:
    """Full selected window: memory + temporal context + current chunk, sorted.

    This is the top-level entry used by the dataset.  The current chunk
    ``[current_frame_idx, current_frame_idx + pred_latent_size)`` is always appended so
    the model has a fixed target region at the end of the window.
    """
    memory_indices = select_aligned_memory_frames(
        w2c_list, current_frame_idx,
        memory_frames=memory_frames,
        temporal_context_size=temporal_context_size,
        pred_latent_size=pred_latent_size,
        points_local=points_local,
        fov_h_deg=fov_h_deg,
        fov_v_deg=fov_v_deg,
        distance_radius=distance_radius,
    )
    current_end = min(current_frame_idx + pred_latent_size, len(w2c_list))
    memory_indices.extend(range(current_frame_idx, current_end))
    return sorted(set(memory_indices))


def make_points_local(n_points: int = 20000, radius: float = 8.0, seed: int = 0) -> np.ndarray:
    """Precompute (and cache) the Monte-Carlo point cloud shared by all similarity calls."""
    rng = np.random.RandomState(seed)
    return generate_points_in_sphere(n_points, radius, rng=rng)
