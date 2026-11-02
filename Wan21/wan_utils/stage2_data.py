"""Shared temporal contract and length-aware sampling for Stage 2."""

import argparse
from collections import deque
import copy
import json
import math
import multiprocessing
import queue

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
    targets = _integer(getattr(config, "prediction_chunks", 1), "prediction_chunks")
    minimum = memory + (replay + targets) * chunk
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
    target_frames = config.pred_latent_size * getattr(config, "prediction_chunks", 1)
    shape = list(getattr(config, "image_or_video_shape",
                         [1, config.memory_frames + target_frames, 16, 60, 104]))
    if (len(shape) != 5 or any(type(dim) is not int or dim < 1 for dim in shape)
            or shape[1] != config.memory_frames + target_frames or shape[2] != 16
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
    recipe = getattr(config, "stage2_recipe", "legacy")
    if recipe not in ("legacy", "packed_teacher_forcing"):
        raise ValueError(f"unknown Stage 2 recipe: {recipe}")
    if recipe == "legacy":
        if (getattr(config, "prediction_chunks", 1) != 1
                or getattr(config.model_kwargs, "packed_memory", False)):
            raise ValueError("multiple prediction chunks/packed memory require packed_teacher_forcing")
    else:
        if (not getattr(config.model_kwargs, "packed_memory", False)
                or config.memory_strategy != "complementary"
                or config.model_kwargs.memory_recent_frames != config.temporal_context_size):
            raise ValueError("packed teacher forcing requires matching complementary memory settings")
        factor = _integer(config.model_kwargs.memory_compression_factor, "memory_compression_factor")
        if any(size % (2 * factor) for size in config.image_or_video_shape[-2:]):
            raise ValueError("latent spatial dimensions must be divisible by twice the compression factor")
        _integer(config.short_causal_steps, "short_causal_steps", minimum=0)
        _integer(config.lr_warmup_steps, "lr_warmup_steps", minimum=0)
        _integer(config.lr_decay_steps, "lr_decay_steps")
        if config.lr_decay_steps <= config.lr_warmup_steps or not 0 < config.lr_min_ratio <= 1:
            raise ValueError("invalid warmup/cosine learning-rate schedule")
        if not 0 <= config.teacher_context_sigma < 1:
            raise ValueError("teacher_context_sigma must lie in [0,1)")
        if type(config.timed_video_primary) is not bool or not 0 <= config.auxiliary_fraction < 1:
            raise ValueError("invalid timed-video/auxiliary sampling policy")


def stage2_learning_rate(config, completed_steps):
    """A step-indexed schedule needs no additional mutable state on resume."""
    if getattr(config, "stage2_recipe", "legacy") == "legacy":
        return config.lr
    if completed_steps < config.lr_warmup_steps:
        return config.lr * (completed_steps + 1) / max(1, config.lr_warmup_steps)
    progress = min(1.0, (completed_steps - config.lr_warmup_steps)
                   / (config.lr_decay_steps - config.lr_warmup_steps))
    ratio = config.lr_min_ratio + (1 - config.lr_min_ratio) * (1 + math.cos(math.pi * progress)) / 2
    return config.lr * ratio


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
                 auxiliary_indices=None, sequence_lengths=None, chunk_size=4,
                 auxiliary_fraction=None):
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
        self.auxiliary_fraction = auxiliary_fraction
        self.draws = 0
        if auxiliary_indices is not None and (sequence_lengths is None or chunk_size < 1):
            raise ValueError("auxiliary sampling requires sequence lengths and a positive chunk size")

    def __iter__(self):
        generator = torch.Generator().manual_seed(
            self.seed + getattr(self.sampler, "epoch", 0) * getattr(self.sampler, "num_replicas", 1)
            + getattr(self.sampler, "rank", 0))
        for index in self.sampler:
            horizon = self.horizon()
            sample = self.select(index, horizon, self.draws, generator)
            self.draws += 1
            yield sample

    def select(self, index, horizon, draw, generator):
        eligible = self.eligible_indices[horizon]
        eligible_set = self.eligible_sets[horizon]
        auxiliary_draw = (draw % 2 == 1 if self.auxiliary_fraction is None else
                          torch.rand((), generator=generator).item() < self.auxiliary_fraction)
        auxiliary = (self.auxiliary_indices is not None
                     and len(self.auxiliary_indices[horizon]) > 0 and auxiliary_draw)
        if auxiliary:
            eligible = self.auxiliary_indices[horizon]
            eligible_set = self.auxiliary_sets[horizon]
        if index not in eligible_set:
            index = int(eligible[torch.randint(len(eligible), (), generator=generator).item()])
        if auxiliary:
            effective = min(horizon, int(self.sequence_lengths[index]) // self.chunk_size * self.chunk_size)
            return index, horizon, effective
        return index, horizon

    def __len__(self):
        return len(self.sampler)


class _RecordedTrainingDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, initial_states):
        self.dataset = dataset
        self.initial_states = initial_states

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, request):
        from wan_utils.training_resume import restore_rng

        key, batch, slot, rng = request
        if rng is not None:
            restore_rng(rng, torch.device("cpu"))
        return self.dataset[key], batch, slot


def _record_worker_initial_rng(worker):
    from wan_utils.training_resume import capture_rng

    dataset = torch.utils.data.get_worker_info().dataset
    dataset.initial_states.put((worker, capture_rng(torch.device("cpu"))))


def _record_training_batch(samples):
    from wan_utils.training_resume import capture_rng

    batch_ids = {sample[1] for sample in samples}
    slots = {sample[2] for sample in samples}
    if len(batch_ids) != 1 or len(slots) != 1:
        raise ValueError("training batch mixed incompatible data requests")
    return (torch.utils.data.default_collate([sample[0] for sample in samples]),
            samples[0][1], samples[0][2], capture_rng(torch.device("cpu")))


class _RecordedBatchPlan(torch.utils.data.Sampler):
    """Journal the original sampler's issued requests, including the prefetch queue."""

    def __init__(self, sampling, batch_size, workers):
        self.sampling = sampling
        self.batch_size = batch_size
        self.workers = workers
        self.epoch = 0
        self.position = 0
        self.issued_in_epoch = 0
        self.issued = 0
        self.pending = deque()
        self.worker_states = {}
        self.generator = None

    def __len__(self):
        return len(self.sampling) // self.batch_size

    def __iter__(self):
        self.sampling.sampler.set_epoch(self.epoch)
        indices = list(self.sampling.sampler)
        if self.generator is None:
            self.generator = torch.Generator().manual_seed(
                self.sampling.seed + self.epoch * self.sampling.sampler.num_replicas
                + self.sampling.sampler.rank)
        restored_slots = set()

        def requests(batch):
            number, slot, keys = batch
            state = None
            if self.workers and slot not in restored_slots:
                state = self.worker_states.get(slot)
                restored_slots.add(slot)
            return [(key, number, slot, state if index == 0 else None)
                    for index, key in enumerate(keys)]

        for batch in list(self.pending):
            yield requests(batch)
        while self.position < len(indices):
            keys = []
            for _ in range(min(self.batch_size, len(indices) - self.position)):
                key = self.sampling.select(indices[self.position], self.sampling.horizon(),
                                           self.sampling.draws, self.generator)
                self.sampling.draws += 1
                self.position += 1
                keys.append(key)
            if len(keys) != self.batch_size:
                break
            batch = (self.issued, self.issued_in_epoch % max(self.workers, 1), keys)
            self.issued += 1
            self.issued_in_epoch += 1
            self.pending.append(batch)
            yield requests(batch)

    def advance_epoch(self):
        if self.pending:
            raise RuntimeError("cannot advance epoch with unconsumed training batches")
        self.epoch += 1
        self.position = 0
        self.issued_in_epoch = 0
        self.generator = None


class ResumableTrainingLoader:
    """Keep legacy sampling/RNG behavior while saving the exact consumed/prefetched state."""

    def __init__(self, dataset, sampler, config, horizon, eligible_indices, auxiliary_indices,
                 sequence_lengths, *, pin_memory=True):
        sampling = HorizonSampler(sampler, horizon, eligible_indices, config.seed,
                                  auxiliary_indices, sequence_lengths, config.pred_latent_size,
                                  getattr(config, "auxiliary_fraction", None))
        self.workers = int(config.num_workers)
        self.accumulation = int(config.grad_accum_steps)
        self.plan = _RecordedBatchPlan(sampling, int(config.batch_size), self.workers)
        if len(self.plan) == 0:
            raise ValueError("not enough samples for one per-rank batch")
        self.initial_states = multiprocessing.get_context().Queue() if self.workers else None
        options = {"persistent_workers": True, "prefetch_factor": 2} if self.workers else {}
        self.loader = torch.utils.data.DataLoader(
            _RecordedTrainingDataset(dataset, self.initial_states), batch_sampler=self.plan,
            num_workers=self.workers, pin_memory=pin_memory, collate_fn=_record_training_batch,
            worker_init_fn=_record_worker_initial_rng if self.workers else None, **options)
        self.next_batch = 0
        self.iterator = None
        self.inflight = None
        self.epoch_rng = None
        self.resume_iterator = False
        self.workers_initialized = False

    def __iter__(self):
        return self

    def _start_iterator(self):
        from wan_utils.training_resume import capture_rng, restore_rng

        state = capture_rng(torch.device("cpu"))
        if self.resume_iterator:
            restore_rng(self.epoch_rng, torch.device("cpu"))
            try:
                self.iterator = iter(self.loader)
            finally:
                restore_rng(state, torch.device("cpu"))
            self.resume_iterator = False
        else:
            self.epoch_rng = state
            self.iterator = iter(self.loader)
        if self.workers and not self.workers_initialized:
            try:
                for _ in range(self.workers):
                    slot, initial = self.initial_states.get(timeout=60)
                    self.plan.worker_states.setdefault(slot, initial)
            except queue.Empty as exc:
                raise RuntimeError("data workers failed to report their initial RNG states") from exc
            self.workers_initialized = True

    def __next__(self):
        if self.inflight is not None:
            raise RuntimeError("commit the consumed training batch before requesting another")
        if self.iterator is None:
            self._start_iterator()
        try:
            batch, number, slot, state = next(self.iterator)
        except StopIteration:
            self.plan.advance_epoch()
            self._start_iterator()
            batch, number, slot, state = next(self.iterator)
        if number != self.next_batch:
            raise RuntimeError("training loader returned an out-of-order batch")
        self.inflight = number, slot, state
        return batch

    def commit_batch(self):
        if self.inflight is None or not self.plan.pending:
            raise RuntimeError("no consumed batch to commit")
        number, slot, state = self.inflight
        recorded = self.plan.pending.popleft()
        if recorded[:2] != (number, slot):
            raise RuntimeError("prefetch journal disagrees with consumed training batch")
        if self.workers:
            self.plan.worker_states[slot] = state
        self.next_batch += 1
        self.inflight = None

    def _layout(self):
        sampler = self.plan.sampling.sampler
        return {"rank": sampler.rank, "replicas": sampler.num_replicas, "workers": self.workers,
                "batch_size": self.plan.batch_size, "batches_per_epoch": len(self.plan),
                "accumulation": self.accumulation}

    def state_dict(self):
        if self.inflight is not None or self.epoch_rng is None:
            raise ValueError("cannot checkpoint an uncommitted or uninitialized data loader")
        return copy.deepcopy({
            "version": 2, "layout": self._layout(), "next_batch": self.next_batch,
            "epoch": self.plan.epoch, "position": self.plan.position,
            "issued_in_epoch": self.plan.issued_in_epoch, "issued": self.plan.issued,
            "pending": list(self.plan.pending), "draws": self.plan.sampling.draws,
            "sampler_rng": self.plan.generator.get_state(), "epoch_rng": self.epoch_rng,
            "worker_states": self.plan.worker_states,
        })

    def load_state_dict(self, state, step):
        if (state.get("version") != 2 or state.get("layout") != self._layout()
                or state.get("next_batch") != step * self.accumulation
                or state.get("issued", -1) < state["next_batch"]
                or [batch[0] for batch in state["pending"]]
                != list(range(state["next_batch"], state["issued"]))
                or not 0 <= state["position"] <= len(self.plan.sampling.sampler)
                or set(state["worker_states"]) != set(range(self.workers))):
            raise ValueError("training data cursor/layout does not match the saved optimizer step")
        self.next_batch = state["next_batch"]
        self.plan.epoch = state["epoch"]
        self.plan.position = state["position"]
        self.plan.issued_in_epoch = state["issued_in_epoch"]
        self.plan.issued = state["issued"]
        self.plan.pending = deque(state["pending"])
        self.plan.sampling.draws = state["draws"]
        self.plan.generator = torch.Generator().set_state(state["sampler_rng"])
        self.plan.worker_states = copy.deepcopy(state["worker_states"])
        self.epoch_rng = state["epoch_rng"]
        self.resume_iterator = True

    def close(self):
        self.iterator = None
        self.loader = None
        if self.initial_states is not None:
            self.initial_states.close()
            self.initial_states = None


def report_coverage(dataset, config, eligible):
    fps, minimum, _ = data_requirements(config)
    print(f"Stage 2 data: rows={len(dataset)}, minimum={minimum}, video_fps={fps:g}", flush=True)
    for horizon, indices in eligible.items():
        suffix = (" (timed video required)" if horizon == max(config.horizon_frames)
                  or getattr(config, "timed_video_primary", False) else "")
        print(f"  horizon={horizon}: {len(indices)} full / {len(dataset.auxiliary_indices[horizon])} auxiliary rows, "
              f"{(4 * horizon - 3) / fps:.4f}s playback{suffix}", flush=True)


def validate_lmdb(data_path, config, check_records=False):
    from wan_utils.dataset import CameraMemoryLMDBDataset

    dataset = CameraMemoryLMDBDataset(
        str(data_path), memory_frames=config.memory_frames,
        temporal_context_size=config.temporal_context_size, pred_latent_size=config.pred_latent_size,
        include_replay=True, replay_chunks=config.replay_chunks, validate_on_init=True,
        prediction_chunks=getattr(config, "prediction_chunks", 1))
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
