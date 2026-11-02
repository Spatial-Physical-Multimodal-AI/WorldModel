"""Stage 2 trainer with strict Stage 1 initialization and real gradient accumulation."""

from contextlib import nullcontext
from datetime import timedelta
import gc
import os
from pathlib import Path
import time

from omegaconf import OmegaConf
import torch
import torch.distributed as dist
import wandb

from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.dataset import CameraMemoryLMDBDataset
from wan_utils.distributed import (
    EMA_FSDP, fsdp_wrap, get_fsdp_process_group,
    get_sp_data_sampler, launch_distributed_job,
)
from wan_utils.misc import set_seed
from wan_utils.stage2_data import (
    ResumableTrainingLoader, report_coverage, stage2_learning_rate, validate_training_config,
)
from wan_utils.training_resume import (
    TrainingCheckpoints, build_contract, restore_rng,
)


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0
        validate_training_config(config)
        if not Path(config.generator_ckpt).is_file():
            raise FileNotFoundError(f"Stage 2 requires a Stage 1 checkpoint: {config.generator_ckpt}")
        self.accumulation = int(config.grad_accum_steps)
        self.packed = getattr(config, "stage2_recipe", "legacy") == "packed_teacher_forcing"
        self.target_frames = config.pred_latent_size * getattr(config, "prediction_chunks", 1)
        self.horizon_frames = list(config.horizon_frames)
        self.horizon_steps = list(config.horizon_steps)
        prevalidated = getattr(config, "data_prevalidated", False)
        if int(os.environ.get("RANK", 0)) == 0:
            mode = ("prevalidated; loading lengths/timing only, payload checks skipped"
                    if prevalidated else "validating records and loading lengths/timing")
            print(f"[Data] {mode}: {config.data_path}", flush=True)
        self.dataset = CameraMemoryLMDBDataset(
            config.data_path, memory_frames=config.memory_frames,
            temporal_context_size=config.temporal_context_size, pred_latent_size=config.pred_latent_size,
            memory_strategy=config.memory_strategy, bank_capacity=config.memory_bank_capacity,
            memory_ridge=config.memory_ridge, include_replay=True,
            replay_chunks=config.replay_chunks, include_bootstrap=True,
            horizon_tail_probability=config.horizon_tail_probability,
            validate_on_init=not prevalidated,
            prediction_chunks=getattr(config, "prediction_chunks", 1))
        try:
            self.eligible_indices = self.dataset.validate_curriculum(config)
        except ValueError:
            self.dataset.close()
            raise
        if int(os.environ.get("RANK", 0)) == 0:
            report_coverage(self.dataset, config, self.eligible_indices)
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job(sp_size=1)
        rank = dist.get_rank()
        self.is_main_process = rank == 0
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.disable_wandb = config.disable_wandb
        self.control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
        self.output_path = config.logdir
        self.checkpoints = TrainingCheckpoints(
            self.output_path, self.device, build_contract(config, self.dataset, self.device),
            self.control_group)
        resume_weights = self.checkpoints.select(getattr(config, "resume_from", "none"))
        self.output_path = str(self.checkpoints.output)
        config.logdir = self.output_path
        set_seed(config.seed)
        from model.camera_memory_diffusion import CameraMemoryDiffusion
        self.model = CameraMemoryDiffusion(config, device=self.device)
        load_generator_checkpoint(self.model.generator, resume_weights or config.generator_ckpt)
        if self.is_main_process:
            label = "resume generator" if resume_weights else "Stage 1 generator"
            print(f"Strictly loaded {label}: {resume_weights or config.generator_ckpt}", flush=True)
        group = get_fsdp_process_group()
        self.model.generator = fsdp_wrap(
            self.model.generator, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision, wrap_strategy=config.generator_fsdp_wrap_strategy,
            process_group=group)
        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision, wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            process_group=group)
        self.model.generator.train()
        self.model.text_encoder.eval()
        set_seed(config.seed + rank)
        self.generator_optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.generator.parameters() if parameter.requires_grad],
            lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay)
        self.generator_ema = None
        self.max_grad_norm = getattr(config, "max_grad_norm", 1.0)
        base_sampler = get_sp_data_sampler(self.dataset, shuffle=True, drop_last=False)
        self.sampler = ResumableTrainingLoader(
            self.dataset, base_sampler, config, self.current_horizon, self.eligible_indices,
            self.dataset.auxiliary_indices, self.dataset.sequence_lengths)
        self.step, self.generator_ema, resume_rng = self.checkpoints.restore(
            self.model.generator, self.generator_optimizer, self.sampler)
        self.loader = self.sampler.loader
        self.dataloader = self.sampler
        if self.is_main_process and not self.disable_wandb:
            wandb.init(config=OmegaConf.to_container(config, resolve=True), name=config.config_name,
                       project=config.wandb_project, dir=config.wandb_save_dir or None)
        if resume_rng is not None:
            restore_rng(resume_rng, self.device)
            if self.is_main_process:
                print(f"[Resume] AdamW, RNG, EMA and data position restored; next optimizer step={self.step + 1}",
                      flush=True)
        self.last_saved_step = self.step if resume_rng is not None else 0

    def current_horizon(self):
        stage = max(index for index, step in enumerate(self.horizon_steps) if step <= self.step)
        return int(self.horizon_frames[stage])

    def _training_choices(self):
        start = self.config.replay_start_step
        ramp = max(1, self.config.replay_ramp_steps)
        probability = self.config.replay_probability * min(1.0, max(0.0, (self.step - start) / ramp))
        choice = torch.tensor([0, self.config.memory_frames], dtype=torch.int64, device=self.device)
        if self.is_main_process:
            bootstrap_probability = (1.0 if self.packed and self.step < self.config.short_causal_steps
                                     else self.config.bootstrap_probability)
            if torch.rand((), device=self.device) < bootstrap_probability:
                choice[1] = self.config.pred_latent_size * torch.randint(
                    self.config.memory_frames // self.config.pred_latent_size, (), device=self.device)
            else:
                choice[0] = torch.rand((), device=self.device) < probability
        # FSDP ranks must execute the same number of replay forward passes.
        dist.broadcast(choice, src=0)
        return bool(choice[0].item()), (None if choice[1] == self.config.memory_frames else int(choice[1].item()))

    def train_one_step(self):
        horizon = self.current_horizon()
        learning_rate = stage2_learning_rate(self.config, self.step)
        for group in self.generator_optimizer.param_groups:
            group["lr"] = learning_rate
        self.generator_optimizer.zero_grad(set_to_none=True)
        use_replay, bootstrap_prefix = self._training_choices()
        loss_sum = torch.zeros((), device=self.device)
        sigma_sum = torch.zeros((), device=self.device)
        frame_sum = torch.zeros((), device=self.device)
        effective_sum = torch.zeros((), device=self.device)
        full_sum = torch.zeros((), device=self.device)
        for micro_step in range(self.accumulation):
            batch = next(self.dataloader)
            tensors = {
                name: value.to(self.device, dtype=self.dtype if name.endswith("latent") else value.dtype)
                for name, value in batch.items() if isinstance(value, torch.Tensor)
                and (not name.startswith("replay_") or use_replay)
                and (not name.startswith("bootstrap_") or bootstrap_prefix is not None)
            }
            prompts = list(batch["prompts"])
            for index in range(len(prompts)):
                if torch.rand((), device=self.device) < self.config.condition_dropout:
                    prompts[index] = self.config.negative_prompt
            with torch.no_grad():
                conditional = self.model.text_encoder(text_prompts=prompts)
            sync = (nullcontext() if micro_step == self.accumulation - 1
                    else self.model.generator.no_sync())
            with sync:
                loss, metrics = self.model.generator_loss(
                    image_or_video_shape=list(tensors["clean_latent"].shape),
                    conditional_dict=conditional, unconditional_dict={},
                    clean_latent=tensors["clean_latent"], viewmats=tensors["viewmats"], Ks=tensors["Ks"],
                    memory_mask=tensors["memory_mask"], frame_indices=tensors["frame_indices"],
                    replay_dict=tensors, use_replay=use_replay,
                    bootstrap_prefix_frames=bootstrap_prefix)
                finite = torch.isfinite(loss).to(torch.int32)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError("non-finite Stage 2 training loss")
                (loss / self.accumulation).backward()
            self.sampler.commit_batch()
            loss_sum += loss.detach() / self.accumulation
            sigma_sum += metrics["memory_sigma"] / self.accumulation
            target_frame = (loss.new_tensor(bootstrap_prefix) if bootstrap_prefix is not None
                            else tensors["frame_indices"][:, -self.target_frames].float().mean())
            frame_sum += target_frame / self.accumulation
            if bootstrap_prefix is None:
                effective_sum += tensors["effective_horizon"].float().mean() / self.accumulation
                full_sum += ((tensors["effective_horizon"] == tensors["requested_horizon"])
                             & tensors["timed_video"]).float().mean() / self.accumulation
            else:
                effective_sum += (bootstrap_prefix + self.target_frames) / self.accumulation
        grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("non-finite Stage 2 generator gradients")
        self.generator_optimizer.step()
        self.step += 1
        if self.config.ema_weight and self.step >= self.config.ema_start_step:
            if self.generator_ema is None:
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)
            else:
                self.generator_ema.update(self.model.generator)
        dist.all_reduce(loss_sum)
        dist.all_reduce(sigma_sum)
        dist.all_reduce(frame_sum)
        dist.all_reduce(effective_sum)
        dist.all_reduce(full_sum)
        metrics = {
            "generator_loss": loss_sum.item() / dist.get_world_size(),
            "generator_grad_norm": grad_norm.item(),
            "memory_sigma": sigma_sum.item() / dist.get_world_size(),
            "replay": int(use_replay), "horizon_frames": horizon,
            "target_frame_mean": frame_sum.item() / dist.get_world_size(),
            "effective_horizon_mean": effective_sum.item() / dist.get_world_size(),
            "timed_full_horizon_fraction": full_sum.item() / dist.get_world_size(),
            "prefix_frames": metrics["prefix_frames"],
            "learning_rate": learning_rate,
            "supervised_latent_frames": self.target_frames,
        }
        if self.is_main_process:
            print(f"step={self.step} loss={metrics['generator_loss']:.6f} "
                  f"grad_norm={metrics['generator_grad_norm']:.6f} "
                  f"horizon={metrics['horizon_frames']} target_frame={metrics['target_frame_mean']:.1f} "
                  f"effective_horizon={metrics['effective_horizon_mean']:.1f} "
                  f"timed_full={metrics['timed_full_horizon_fraction']:.2f} "
                  f"replay={int(use_replay)}"
                  + (f" lr={learning_rate:.8g} supervised_latents={self.target_frames} "
                     f"phase={'short_causal' if self.step <= self.config.short_causal_steps else 'long_memory'}"
                     if self.packed else ""), flush=True)
            if not self.disable_wandb:
                wandb.log(metrics, step=self.step)
        return metrics

    def save(self):
        self.checkpoints.save(self.model.generator, self.generator_optimizer, self.sampler,
                              self.step, self.config, self.generator_ema)
        self.last_saved_step = self.step

    def train(self):
        max_steps = int(getattr(self.config, "max_steps", 0))
        try:
            while max_steps == 0 or self.step < max_steps:
                started = time.monotonic()
                self.train_one_step()
                if self.step % self.config.gc_interval == 0:
                    gc.collect()
                if self.is_main_process and not self.disable_wandb:
                    wandb.log({"per iteration time": time.monotonic() - started}, step=self.step)
                if not self.config.no_save and self.step % self.config.log_iters == 0:
                    self.save()
            if not self.config.no_save and self.step > self.last_saved_step:
                self.save()
        finally:
            self.dataloader = None
            self.loader = None
            self.sampler.close()
            self.dataset.close()
            self.checkpoints.close()
            if dist.is_initialized():
                dist.destroy_process_group()
