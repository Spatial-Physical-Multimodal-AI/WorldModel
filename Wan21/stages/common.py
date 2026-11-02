"""Shared distributed training infrastructure; stage-specific logic lives in subpackages."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import time

from omegaconf import OmegaConf
import torch
import torch.distributed as dist

from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.distributed import EMA_FSDP, fsdp_wrap, get_fsdp_process_group, get_sp_data_sampler, launch_distributed_job
from wan_utils.misc import set_seed
from wan_utils.stage2_data import ResumableTrainingLoader
from wan_utils.training_resume import TrainingCheckpoints, build_contract, file_digest, restore_rng

ROOT = Path(__file__).resolve().parents[2]


def learning_rate(config, completed_steps):
    if completed_steps < config.lr_warmup_steps:
        return config.lr * (completed_steps + 1) / max(1, config.lr_warmup_steps)
    fraction = min(1.0, (completed_steps - config.lr_warmup_steps)
                   / (config.lr_decay_steps - config.lr_warmup_steps))
    return config.lr * (config.lr_min_ratio + (1 - config.lr_min_ratio)
                        * (1 + math.cos(math.pi * fraction)) / 2)


def stage_contract(config, dataset, device):
    contract = build_contract(config, dataset, device)
    paths = [ROOT / "Wan21/stages/__init__.py", ROOT / "Wan21/stages/common.py",
             ROOT / "Wan21/stages/data.py", ROOT / f"Wan21/stage{config.pipeline_stage}_train.py"]
    for stage in range(2, config.pipeline_stage + 1):
        paths += sorted((ROOT / f"Wan21/stages/stage{stage}").rglob("*.py"))
    paths += sorted((ROOT / "shared/algorithms").rglob("*.py"))
    for path in paths:
        contract["code"][str(path.relative_to(ROOT))] = file_digest(path)["sha256"]
    return contract


def validate_common(config):
    for name in ("batch_size", "grad_accum_steps", "total_batch_size", "max_steps", "log_iters",
                 "num_frame_per_block", "num_train_timestep", "lr_decay_steps"):
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.num_train_timestep != 1000 or config.num_frame_per_block != 4:
        raise ValueError("these stages use 1000 diffusion timesteps and four-latent blocks")
    if not 0 <= config.lr_warmup_steps < config.lr_decay_steps or not 0 < config.lr_min_ratio <= 1:
        raise ValueError("invalid warmup/cosine schedule")
    for name in ("lr", "max_grad_norm", "timestep_shift"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 <= config.condition_dropout < 1 or not 0 <= config.auxiliary_fraction < 1:
        raise ValueError("invalid conditioning/source mixture")
    if (type(config.num_workers) is not int or config.num_workers < 0
            or config.model_kwargs.timestep_shift != config.timestep_shift
            or not config.model_kwargs.use_camera):
        raise ValueError("invalid data worker or camera/scheduler configuration")
    expected = config.batch_size * int(os.environ.get("WORLD_SIZE", "1")) * config.grad_accum_steps
    if expected != config.total_batch_size:
        raise ValueError(f"effective batch {expected} != requested global batch {config.total_batch_size}")
    if not Path(config.generator_ckpt).is_file():
        raise FileNotFoundError(f"required preceding-stage checkpoint is missing: {config.generator_ckpt}")


def command_line(default_config):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default=default_config)
    parser.add_argument("--logdir", required=True, help="checkpoint directory")
    parser.add_argument("--log_dir", required=True, help="console/metrics directory")
    parser.add_argument("--resume_from", default="none")
    parser.add_argument("--resume_code_migration",
                        help="explicit code-only checkpoint migration with exact before/after hashes")
    parser.add_argument("--generator_ckpt")
    parser.add_argument("--max_steps", type=int)
    args = parser.parse_args()
    config = OmegaConf.merge(OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
                             OmegaConf.load(args.config_path))
    config.logdir = args.logdir
    config.wandb_save_dir = args.log_dir
    config.resume_from = args.resume_from
    if args.resume_code_migration is not None:
        config.resume_code_migration = args.resume_code_migration
    config.config_name = Path(args.config_path).stem
    config.sp_size = 1
    config.no_save = False
    config.disable_wandb = True
    config.no_visualize = True
    if args.generator_ckpt is not None:
        config.generator_ckpt = args.generator_ckpt
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    return config


class StageTrainer:
    def build_dataset(self, config):
        raise NotImplementedError

    def build_model(self, config, device):
        raise NotImplementedError

    def initialize_weights(self, generator, path, resuming):
        load_generator_checkpoint(generator, path)

    def parameter_groups(self):
        return [dict(params=[p for p in self.model.generator.parameters() if p.requires_grad], lr_scale=1.0)]

    def current_horizon(self):
        index = max(i for i, step in enumerate(self.config.horizon_steps) if step <= self.step)
        return int(self.config.horizon_frames[index])

    def __init__(self, config):
        validate_common(config)
        self.config, self.step = config, 0
        self.accumulation = config.grad_accum_steps
        self.dataset = self.build_dataset(config)
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job(sp_size=1)
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
        self.checkpoints = TrainingCheckpoints(
            config.logdir, self.device, stage_contract(config, self.dataset, self.device),
            self.control_group)
        resume = self.checkpoints.select(
            config.resume_from, code_migration=getattr(config, "resume_code_migration", None))
        config.logdir = str(self.checkpoints.output)
        set_seed(config.seed)
        self.model = self.build_model(config, self.device)
        self.initialize_weights(self.model.generator, resume or config.generator_ckpt, resume is not None)
        if self.rank == 0:
            print(f"[Stage {config.pipeline_stage}] Strictly loaded {resume or config.generator_ckpt}", flush=True)
            print(f"[Batch] global={config.total_batch_size} = per_rank={config.batch_size} "
                  f"x ranks={dist.get_world_size()} x accumulation={self.accumulation}", flush=True)
        group = get_fsdp_process_group()
        for name in ("generator", "text_encoder"):
            setattr(self.model, name, fsdp_wrap(
                getattr(self.model, name), sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision, wrap_strategy="size", process_group=group))
        self.model.generator.train()
        self.model.text_encoder.eval()
        set_seed(config.seed + self.rank)
        self.optimizer = torch.optim.AdamW(
            self.parameter_groups(), lr=config.lr, betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay)
        self.sampler = ResumableTrainingLoader(
            self.dataset, get_sp_data_sampler(self.dataset, shuffle=True, drop_last=False),
            config, self.current_horizon, self.dataset.eligible_indices,
            self.dataset.auxiliary_indices, self.dataset.sequence_lengths)
        self.step, self.ema, rng = self.checkpoints.restore(self.model.generator, self.optimizer, self.sampler)
        self.last_saved_step = self.step
        self.log_dir = Path(config.wandb_save_dir)
        if self.rank == 0:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(config, self.log_dir / "resolved_config.yaml")
        if rng is not None:
            restore_rng(rng, self.device)
            if self.rank == 0:
                print(f"[Resume] Full model/AdamW/EMA/RNG/data restored; next optimizer step={self.step + 1}",
                      flush=True)

    def train_one_step(self):
        started = time.monotonic()
        rate = learning_rate(self.config, self.step)
        for group in self.optimizer.param_groups:
            group["lr"] = rate * group["lr_scale"]
        self.optimizer.zero_grad(set_to_none=True)
        sums = {}
        for micro in range(self.accumulation):
            batch = next(self.sampler)
            tensors = {
                name: value.to(self.device, dtype=self.dtype if name.endswith("_latent") else value.dtype)
                for name, value in batch.items() if isinstance(value, torch.Tensor)
            }
            prompts = list(batch["prompts"])
            for i in range(len(prompts)):
                if torch.rand((), device=self.device) < self.config.condition_dropout:
                    prompts[i] = self.config.negative_prompt
            with torch.no_grad():
                conditional = self.model.text_encoder(text_prompts=prompts)
            context = nullcontext() if micro == self.accumulation - 1 else self.model.generator.no_sync()
            with context:
                loss, metrics = self.model.loss(tensors, conditional, self.step)
                finite = torch.isfinite(loss).to(torch.int32)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError("non-finite training loss")
                (loss / self.accumulation).backward()
            self.sampler.commit_batch()
            for name, value in {"loss": loss.detach(), **metrics}.items():
                value = torch.as_tensor(value, device=self.device).detach().float()
                if value.numel() != 1 or not torch.isfinite(value):
                    raise ValueError(f"training metric must be a finite scalar: {name}")
                sums[name] = sums.get(name, torch.zeros((), device=self.device)) + value / self.accumulation
        norm = self.model.generator.clip_grad_norm_(self.config.max_grad_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError("non-finite generator gradient")
        self.optimizer.step()
        self.step += 1
        if self.config.ema_weight and self.step >= self.config.ema_start_step:
            if self.ema is None:
                self.ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)
            else:
                self.ema.update(self.model.generator)
        names = sorted(sums)
        values = torch.stack([sums[name] for name in names])
        dist.all_reduce(values)
        metrics = {name: float(value) / dist.get_world_size() for name, value in zip(names, values)}
        metrics.update(step=self.step, lr=rate, grad_norm=float(norm), seconds=time.monotonic() - started)
        if self.rank == 0:
            print(f"step={self.step} loss={metrics['loss']:.6f} grad_norm={metrics['grad_norm']:.6f} "
                  f"lr={rate:.8g} seconds={metrics['seconds']:.2f} "
                  f"global_batch={self.config.total_batch_size} stage={self.config.pipeline_stage}", flush=True)
            with (self.log_dir / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
        return metrics

    def save(self):
        self.checkpoints.save(self.model.generator, self.optimizer, self.sampler,
                              self.step, self.config, self.ema)
        self.last_saved_step = self.step

    def close(self):
        self.sampler.close()
        self.dataset.close()
        self.checkpoints.close()
        if dist.is_initialized():
            dist.destroy_process_group()

    def train(self):
        try:
            while self.step < self.config.max_steps:
                self.train_one_step()
                if self.step == 2 or self.step % self.config.log_iters == 0:
                    self.save()
                if self.step % self.config.gc_interval == 0:
                    gc.collect()
            if self.step > self.last_saved_step:
                self.save()
        finally:
            self.close()
