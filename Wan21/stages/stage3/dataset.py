import random

import numpy as np
import torch

from stages.data import TrajectoryDataset


def revisit_targets(cameras, horizon, gap=16, position_threshold=.1, angle_degrees=15):
    """Pose-proximity candidates, not an assertion of true image overlap/visibility."""
    rotations = cameras[:horizon, :3, :3]
    centers = -np.einsum("tji,tj->ti", rotations, cameras[:horizon, :3, 3])
    candidates = []
    for current in range(max(4, gap), horizon - 16 + 1, 4):
        previous = np.arange(0, current - gap + 1, 4)
        scale = max(float(np.linalg.norm(centers[:current] - centers[0], axis=1).max()), 1e-6)
        distance = np.linalg.norm(centers[previous] - centers[current], axis=1) / scale
        cosine = (np.einsum("ij,tij->t", rotations[current], rotations[previous]) - 1) / 2
        angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        valid = (distance <= position_threshold) & (angle <= angle_degrees)
        for index in np.flatnonzero(valid):
            reference = previous[index]
            excursion = np.linalg.norm(centers[reference:current] - centers[reference], axis=1).max() / scale
            turn = (np.einsum("ij,tij->t", rotations[reference], rotations[reference:current]) - 1) / 2
            max_turn = np.degrees(np.arccos(np.clip(turn, -1, 1))).max()
            valid[index] = excursion >= max(.25, 2 * position_threshold) or max_turn >= 2 * angle_degrees
        if valid.any():
            score = (distance / position_threshold) ** 2 + (angle / angle_degrees) ** 2
            reference = int(previous[np.argmin(np.where(valid, score, np.inf))])
            candidates.append((current, reference))
    return candidates


class RecallDataset(TrajectoryDataset):
    def __init__(self, config):
        if config.recent_frames != 4 or config.target_chunks != 4:
            raise ValueError("GeoRecall uses one recent chunk and four supervised target chunks")
        if config.max_history_frames < max(config.horizon_frames):
            raise ValueError("the observation buffer must cover the longest source horizon")
        super().__init__(config, minimum=20)

    def __getitem__(self, key):
        row = key[0] if isinstance(key, tuple) else key
        latent, prompt, cameras, intrinsics = self.read_trajectory(row)
        requested = key[1] if isinstance(key, tuple) else max(self.config.horizon_frames)
        effective = (key[2] if isinstance(key, tuple) and len(key) == 3
                     else min(requested, len(latent)) if not isinstance(key, tuple) else requested)
        if effective > len(latent) or effective < 20:
            raise ValueError("invalid Stage3 source horizon")
        limit = effective // 4 * 4
        last = limit - 16
        first = 4
        revisits = revisit_targets(cameras, limit, self.config.revisit_gap,
                                   self.config.revisit_position_threshold, self.config.revisit_angle_degrees)
        revisit = bool(revisits) and random.random() < self.config.revisit_probability
        if revisit:
            current, recall_start = random.choice(revisits)
        else:
            if random.random() < self.config.horizon_tail_probability:
                first = max(first, min(last, (3 * limit // 4 + 3) // 4 * 4))
            current = random.randrange(first, last + 1, 4)
            recall_start = random.randrange(0, current // 4) * 4
        size = self.config.max_history_frames
        history = torch.zeros(size, *latent.shape[1:], dtype=torch.float16)
        history[:limit] = torch.from_numpy(latent[:limit].copy())
        views = torch.eye(4).repeat(size, 1, 1)
        views[:limit] = torch.from_numpy(cameras[:limit].copy())
        Ks = torch.eye(3).repeat(size, 1, 1)
        Ks[:limit] = torch.from_numpy(intrinsics[:limit].copy())
        return {
            "prompts": prompt, "history_latent": history, "history_viewmats": views,
            "history_Ks": Ks, "history_ids": torch.arange(size),
            "history_valid": torch.arange(size) < limit,
            "window_indices": torch.arange(current - 4, current + 16),
            "recall_indices": torch.arange(recall_start, recall_start + 4),
            "source_horizon": torch.tensor(limit), "target_start": torch.tensor(current),
            "revisit_available": torch.tensor(bool(revisits)), "revisit_selected": torch.tensor(revisit),
        }
