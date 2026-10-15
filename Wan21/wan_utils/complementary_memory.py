"""Bounded context-residual memory using existing VAE latents, without learned weights."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def latent_descriptor(latents: np.ndarray) -> np.ndarray:
    """Low-resolution appearance and motion; never consumes the prediction target."""
    if latents.ndim != 4 or len(latents) == 0 or not np.isfinite(latents).all():
        raise ValueError("memory latents must be a finite non-empty (T,C,H,W) array")
    values = torch.from_numpy(np.asarray(latents, dtype=np.float32))
    summary = torch.stack((values.mean(0), values[-1] - values[0]))
    descriptor = F.adaptive_avg_pool2d(summary, (4, 4)).flatten().numpy()
    norm = np.linalg.norm(descriptor)
    return descriptor / max(float(norm), 1e-8)


def residual_energy(candidates: np.ndarray, context: np.ndarray, ridge: float = 0.05) -> np.ndarray:
    """Ridge-regularized conditional novelty, computed in the small context Gram space."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive")
    energy = np.einsum("ij,ij->i", candidates, candidates)
    if len(context):
        gram = context @ context.T + ridge * np.eye(len(context), dtype=np.float32)
        cross = context @ candidates.T
        energy -= np.sum(cross * np.linalg.solve(gram, cross), axis=0)
    return np.maximum(energy, 0)


@dataclass
class MemoryChunk:
    start: int
    latents: np.ndarray
    viewmats: np.ndarray
    descriptor: np.ndarray


class ComplementaryMemoryBank:
    """Pinned origin, recent context and an online appearance coreset on CPU.

    Retrieval maximizes information missing from the current context, with a
    weak camera-proximity prior. It does not estimate or rank FOV intersections.
    """

    def __init__(self, memory_frames=20, temporal_context_size=8, chunk_size=4,
                 capacity=16, ridge=0.05):
        if (chunk_size <= 0 or temporal_context_size < chunk_size
                or temporal_context_size % chunk_size or memory_frames % chunk_size
                or memory_frames < temporal_context_size + chunk_size):
            raise ValueError("memory budgets must contain whole chunks, including origin and recent context")
        if capacity < (memory_frames - temporal_context_size) // chunk_size:
            raise ValueError("bank capacity is smaller than the archive retrieval budget")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("memory ridge must be positive")
        self.memory_frames = memory_frames
        self.recent_chunks = temporal_context_size // chunk_size
        self.chunk_size = chunk_size
        self.capacity = capacity
        self.ridge = ridge
        self.archive: list[MemoryChunk] = []
        self.recent: list[MemoryChunk] = []
        self.next_frame = 0

    def append(self, latents: np.ndarray, viewmats: np.ndarray) -> None:
        if len(latents) != self.chunk_size or viewmats.shape != (self.chunk_size, 4, 4):
            raise ValueError("append requires one complete latent/camera chunk")
        if not np.isfinite(viewmats).all():
            raise ValueError("memory cameras must be finite")
        chunk = MemoryChunk(self.next_frame, np.array(latents, copy=True),
                            np.array(viewmats, copy=True), latent_descriptor(latents))
        self.next_frame += self.chunk_size
        if chunk.start == 0:
            self.archive.append(chunk)
        self.recent.append(chunk)
        if len(self.recent) > self.recent_chunks:
            retired = self.recent.pop(0)
            if retired.start != 0:
                self.archive.append(retired)
        if len(self.archive) > self.capacity:
            descriptors = np.stack([item.descriptor for item in self.archive])
            gram = descriptors @ descriptors.T + self.ridge * np.eye(len(descriptors))
            inverse = np.linalg.solve(gram, np.eye(len(descriptors)))
            # Schur complements give every leave-one-out residual in one small solve.
            costs = 1.0 / np.diag(inverse)[1:] - self.ridge
            # For equally redundant chunks retain the older observation.
            remove = len(costs) - int(np.argmin(costs[::-1]))
            self.archive.pop(remove)

    @property
    def stored_frames(self) -> int:
        return len({item.start for item in self.archive + self.recent}) * self.chunk_size

    def select(self, query_viewmats: np.ndarray) -> list[MemoryChunk]:
        if query_viewmats.shape != (self.chunk_size, 4, 4) or not np.isfinite(query_viewmats).all():
            raise ValueError("query must contain a finite camera pose for each target frame")
        if not self.archive:
            return []
        selected = {item.start: item for item in [self.archive[0], *self.recent]}
        candidates = [item for item in self.archive if item.start not in selected]
        budget = self.memory_frames // self.chunk_size
        while len(selected) < budget and candidates:
            descriptors = np.stack([item.descriptor for item in candidates])
            context = np.stack([item.descriptor for item in selected.values()])
            novelty = residual_energy(descriptors, context, self.ridge)
            weights = self._camera_prior(candidates, query_viewmats)
            index = int(np.argmax(novelty * weights))
            item = candidates.pop(index)
            selected[item.start] = item
        return sorted(selected.values(), key=lambda item: item.start)

    def _camera_prior(self, candidates, query):
        def center(matrix):
            return -matrix[:3, :3].T @ matrix[:3, 3]

        query_center = np.mean([center(matrix) for matrix in query], axis=0)
        centers = np.stack([center(item.viewmats[-1]) for item in candidates])
        history = np.stack([center(item.viewmats[-1]) for item in self.archive + self.recent])
        scale = max(float(np.median(np.linalg.norm(history - history[0], axis=1))), 1e-3)
        position_distance = np.sum(((centers - query_center) / scale) ** 2, axis=1)
        direction = query[-1, 2, :3]
        orientation_distance = np.array([
            1.0 - np.clip(np.dot(item.viewmats[-1, 2, :3], direction), -1, 1)
            for item in candidates
        ])
        return 0.25 + 0.75 / (1.0 + position_distance + orientation_distance)


def select_complementary_window(latents, viewmats, current_frame_idx,
                                memory_frames=20, temporal_context_size=8,
                                pred_latent_size=4, capacity=16, ridge=0.05):
    return select_complementary_windows(
        latents, viewmats, [current_frame_idx], memory_frames, temporal_context_size,
        pred_latent_size, capacity, ridge)[0]


def select_complementary_windows(latents, viewmats, targets,
                                 memory_frames=20, temporal_context_size=8,
                                 pred_latent_size=4, capacity=16, ridge=0.05):
    """Build one historical bank for all preceding replay windows and the target."""
    if (not targets or pred_latent_size <= 0 or targets != sorted(set(targets))
            or any(current < memory_frames or current % pred_latent_size
                   or current + pred_latent_size > len(latents) for current in targets)
            or len(viewmats) != len(latents)):
        raise ValueError("targets must be increasing aligned complete chunks after the memory prefix")
    bank = ComplementaryMemoryBank(memory_frames, temporal_context_size, pred_latent_size,
                                   capacity, ridge)
    windows = []
    cursor = 0
    for current in targets:
        while cursor < current:
            bank.append(latents[cursor:cursor + pred_latent_size],
                        viewmats[cursor:cursor + pred_latent_size])
            cursor += pred_latent_size
        selected = bank.select(viewmats[current:current + pred_latent_size])
        indices = [index for item in selected for index in range(item.start, item.start + pred_latent_size)]
        if (len(indices) != memory_frames or len(set(indices)) != memory_frames
                or any(index >= current for index in indices)):
            raise RuntimeError("memory selection did not produce a complete, strictly historical prefix")
        windows.append(indices + list(range(current, current + pred_latent_size)))
    return windows
