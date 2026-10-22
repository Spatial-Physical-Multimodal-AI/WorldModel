"""Shared temporal contract and length-aware sampling for Stage 2."""

import argparse
import json
import math

import numpy as np
import torch
from omegaconf import OmegaConf


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def data_requirements(config):
    fps = float(config.video_fps)
    chunk = _integer(config.pred_latent_size, "pred_latent_size")
    memory = _integer(config.memory_frames, "memory_frames")
    replay = _integer(config.replay_chunks, "replay_chunks")
    horizons = list(config.horizon_frames)
    minimum = memory + (replay + 1) * chunk
    if (not math.isfinite(fps) or fps <= 0 or not horizons or memory % chunk
            or any(type(value) is not int for value in horizons)
            or horizons != sorted(set(horizons))
            or any(value < minimum or value % chunk for value in horizons)):
        raise ValueError("invalid Stage 2 frame rate, memory/replay budget or horizon curriculum")
    recent = _integer(getattr(config, "temporal_context_size", 8), "temporal_context_size")
    capacity = _integer(getattr(config, "memory_bank_capacity", 16), "memory_bank_capacity")
    if recent % chunk or recent < chunk or memory < recent + chunk:
        raise ValueError("memory must fit an origin chunk and whole recent-context chunks")
    if capacity < (memory - recent) // chunk:
        raise ValueError("memory_bank_capacity is smaller than the archive retrieval budget")
    strategy = getattr(config, "memory_strategy", "complementary")
    if strategy not in ("complementary", "fov", "recent") or (strategy == "fov" and chunk != 4):
        raise ValueError("unknown memory_strategy, or FOV baseline requested with a non-4-frame chunk")
    ridge = float(getattr(config, "memory_ridge", 0.05))
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("memory_ridge must be finite and positive")
    return fps, minimum, 4 * max(horizons) - 3


def training_resolution(config):
    shape = list(getattr(config, "image_or_video_shape",
                         [1, config.memory_frames + config.pred_latent_size, 16, 60, 104]))
    if (len(shape) != 5 or any(type(dim) is not int or dim < 1 for dim in shape)
            or shape[1] != config.memory_frames + config.pred_latent_size or shape[2] != 16
            or shape[3] % 2 or shape[4] % 2):
        raise ValueError("image_or_video_shape must be (B,memory+prediction,16,even_H,even_W)")
    return shape[3] * 8, shape[4] * 8


def validate_training_config(config):
    data_requirements(config)
    training_resolution(config)
    if type(getattr(config, "data_prevalidated", False)) is not bool:
        raise ValueError("data_prevalidated must be a boolean")
    steps = list(config.horizon_steps)
    if (len(steps) != len(config.horizon_frames) or not steps or steps[0] != 0
            or any(type(step) is not int or step < 0 for step in steps)
            or steps != sorted(set(steps))):
        raise ValueError("horizon_steps must increase from zero and match horizon_frames")
    for name in ("batch_size", "grad_accum_steps", "total_batch_size", "log_iters",
                 "replay_denoising_steps", "replay_ramp_steps", "sampling_steps"):
        _integer(getattr(config, name), name)
    for name in ("num_workers", "max_steps", "replay_start_step"):
        _integer(getattr(config, name), name, minimum=0)
    _integer(getattr(config, "gc_interval", 100), "gc_interval")
    if (config.num_frame_per_block != config.pred_latent_size
            or config.num_train_timestep != 1000 or getattr(config, "sp_size", 1) != 1
            or getattr(config, "independent_first_frame", False)
            or getattr(config, "teacher_forcing", False) or getattr(config, "tf", False)):
        raise ValueError("Stage 2 requires matching block sizes, 1000 timesteps, sp_size=1 and no teacher forcing/I2V")
    if not config.causal or not config.use_camera or not config.model_kwargs.use_camera:
        raise ValueError("Stage 2 requires a causal generator with camera conditioning")
    if (not math.isfinite(config.timestep_shift) or config.timestep_shift <= 0
            or config.model_kwargs.timestep_shift != config.timestep_shift):
        raise ValueError("training and model timestep_shift must match and be finite/positive")
    for name in ("bootstrap_probability", "replay_probability", "condition_dropout",
                 "horizon_tail_probability", "clean_memory_prob"):
        if not 0 <= getattr(config, name) <= 1:
            raise ValueError(f"{name} must lie in [0,1]")
    replay_sigma = getattr(config, "replay_start_sigma", 0.2)
    if isinstance(replay_sigma, bool) or not isinstance(replay_sigma, (int, float)) or not 0 < replay_sigma < 1:
        raise ValueError("replay_start_sigma must lie in (0,1) for paired history reconstruction")
    if not (0 <= config.recent_sigma_max <= config.memory_sigma_max < 1
            and 0 <= config.inference_memory_sigma < 1):
        raise ValueError("invalid memory/recent/inference sigma limits")
    for name in ("lr", "max_grad_norm", "guidance_scale"):
        if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("beta1", "beta2"):
        if not 0 <= getattr(config, name) < 1:
            raise ValueError(f"{name} must lie in [0,1)")
    decay = getattr(config, "weight_decay", 0.01)
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")


def fixed_fps_indices(nf, target_frames, source_fps, target_fps):
    """Source indices on a fixed time grid, truncated to complete VAE groups."""
    if (nf <= 0 or target_frames <= 0 or not math.isfinite(source_fps)
            or not math.isfinite(target_fps) or not 0 < target_fps <= source_fps):
        raise ValueError("fixed-FPS sampling requires source_fps >= target_fps > 0")
    count = min(target_frames, int(math.floor((nf - 1) * target_fps / source_fps + 1e-6)) + 1)
    count = 1 + 4 * ((count - 1) // 4)
    indices = np.rint(np.arange(count) * source_fps / target_fps).astype(np.int64)
    if indices[-1] >= nf or np.any(np.diff(indices) <= 0):
        raise ValueError("fixed-FPS sampling requires unique in-range source frames")
    return indices


def validate_temporal_metadata(raw, latent_frames):
    info = json.loads(raw)
    if not isinstance(info, dict) or info.get("version") != 1:
        raise ValueError("unsupported Stage 2 temporal metadata; rebuild the LMDB")
    for key in ("source_frames", "video_frames", "source_start_frame", "source_end_frame"):
        if type(info.get(key)) is not int:
            raise ValueError(f"invalid temporal metadata: {key}")
    start, end = info["source_start_frame"], info["source_end_frame"]
    fps = info.get("target_fps")
    if (not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
            or info["video_frames"] != 4 * latent_frames - 3
            or not 0 <= start <= end < info["source_frames"]):
        raise ValueError("temporal metadata does not match the encoded trajectory")
    if info.get("sampling") == "fixed_fps":
        source_fps = info.get("source_fps")
        if (not isinstance(source_fps, (int, float)) or not math.isfinite(source_fps)
                or source_fps < fps):
            raise ValueError("fixed-FPS data requires a valid source FPS >= target FPS")
        elapsed = (end - start) / source_fps
        expected = (info["video_frames"] - 1) / fps
        if abs(elapsed - expected) > 1 / source_fps + 1e-6:
            raise ValueError("source time span disagrees with the training timebase")
    elif info.get("sampling") == "ordered_images":
        if info.get("source_fps") is not None or end - start + 1 != info["video_frames"]:
            raise ValueError("ordered images must retain contiguous frame order without invented FPS")
    else:
        raise ValueError("unknown Stage 2 temporal sampling mode")
    return info


class HorizonSampler(torch.utils.data.Sampler):
    """Alternate full-horizon and auxiliary draws without changing DDP epoch lengths."""

    def __init__(self, sampler, horizon, eligible_indices, seed=0,
                 auxiliary_indices=None, sequence_lengths=None, chunk_size=4):
        self.sampler = sampler
        self.horizon = horizon
        self.eligible_indices = eligible_indices
        self.eligible_sets = {key: set(indices.tolist()) for key, indices in eligible_indices.items()}
        self.seed = seed
        self.auxiliary_indices = auxiliary_indices
        self.auxiliary_sets = ({} if auxiliary_indices is None else {
            key: set(indices.tolist()) for key, indices in auxiliary_indices.items()})
        self.sequence_lengths = sequence_lengths
        self.chunk_size = chunk_size
        self.draws = 0
        if auxiliary_indices is not None and (sequence_lengths is None or chunk_size < 1):
            raise ValueError("auxiliary sampling requires sequence lengths and a positive chunk size")

    def __iter__(self):
        generator = torch.Generator().manual_seed(
            self.seed + getattr(self.sampler, "epoch", 0) * getattr(self.sampler, "num_replicas", 1)
            + getattr(self.sampler, "rank", 0))
        for index in self.sampler:
            horizon = self.horizon()
            eligible = self.eligible_indices[horizon]
            eligible_set = self.eligible_sets[horizon]
            auxiliary = (self.auxiliary_indices is not None
                         and len(self.auxiliary_indices[horizon]) > 0 and self.draws % 2 == 1)
            self.draws += 1
            if auxiliary:
                eligible = self.auxiliary_indices[horizon]
                eligible_set = self.auxiliary_sets[horizon]
            if index not in eligible_set:
                index = int(eligible[torch.randint(len(eligible), (), generator=generator).item()])
            if auxiliary:
                effective = min(horizon, int(self.sequence_lengths[index]) // self.chunk_size * self.chunk_size)
                yield index, horizon, effective
            else:
                yield index, horizon

    def __len__(self):
        return len(self.sampler)


def report_coverage(dataset, config, eligible):
    fps, minimum, _ = data_requirements(config)
    print(f"Stage 2 data: rows={len(dataset)}, minimum={minimum}, video_fps={fps:g}", flush=True)
    for horizon, indices in eligible.items():
        suffix = " (timed video required)" if horizon == max(config.horizon_frames) else ""
        print(f"  horizon={horizon}: {len(indices)} full / {len(dataset.auxiliary_indices[horizon])} auxiliary rows, "
              f"{(4 * horizon - 3) / fps:.4f}s playback{suffix}", flush=True)


def validate_lmdb(data_path, config, check_records=False):
    from wan_utils.dataset import CameraMemoryLMDBDataset

    dataset = CameraMemoryLMDBDataset(
        str(data_path), memory_frames=config.memory_frames,
        temporal_context_size=config.temporal_context_size, pred_latent_size=config.pred_latent_size,
        include_replay=True, replay_chunks=config.replay_chunks, validate_on_init=True)
    try:
        eligible = dataset.validate_curriculum(config)
        if check_records:
            dataset.validate_records()
        report_coverage(dataset, config, eligible)
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description="Check Stage 2 LMDB against the training curriculum on CPU")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--training_config", default="Wan21/configs/causal_camera_memory.yaml")
    parser.add_argument("--check_records", action="store_true",
                        help="also read every latent/camera record and reject non-finite/corrupt contents")
    args = parser.parse_args()
    config = OmegaConf.load(args.training_config)
    validate_training_config(config)
    validate_lmdb(args.data_path, config, check_records=args.check_records)


if __name__ == "__main__":
    main()
