"""Stage 2 continuation with complementary memory and paired history reconstruction."""

import torch

from algorithms.flow_matching import flow_matching_loss
from model.camera_diffusion import CameraCausalDiffusion
from wan_utils.camera_trajectory import normalize_viewmats_tensor
from wan_utils.memory_sampling import denoise_memory_chunk, replace_generated_history


class CameraMemoryDiffusion(CameraCausalDiffusion):
    def _initialize_models(self, args, device):
        super()._initialize_models(args, device, need_vae=False)

    def __init__(self, args, device):
        super().__init__(args, device)
        self.memory_frames = args.memory_frames
        self.pred_latent_size = args.pred_latent_size
        self.memory_sigma_max = getattr(args, "memory_sigma_max", 0.15)
        self.recent_sigma_max = getattr(args, "recent_sigma_max", 0.08)
        self.clean_memory_prob = getattr(args, "clean_memory_prob", 0.25)
        self.replay_steps = getattr(args, "replay_denoising_steps", 4)
        self.replay_start_sigma = getattr(args, "replay_start_sigma", 0.2)
        self.inference_memory_sigma = getattr(args, "inference_memory_sigma", 0.0)
        if not (0 <= self.recent_sigma_max <= self.memory_sigma_max < 1
                and 0 <= self.clean_memory_prob <= 1):
            raise ValueError("invalid memory corruption schedule")
        if not 0 < self.replay_start_sigma < 1:
            raise ValueError("paired history replay requires replay_start_sigma in (0,1)")
        if self.memory_frames % self.pred_latent_size or self.pred_latent_size != self.num_frame_per_block:
            raise ValueError("memory and prediction sizes must align with the model's temporal blocks")

    def generator_loss(
        self, image_or_video_shape, conditional_dict, unconditional_dict,
        clean_latent, initial_latent=None, viewmats=None, Ks=None, memory_mask=None,
        frame_indices=None, replay_dict=None, use_replay=False,
        bootstrap_prefix_frames=None,
    ):
        if getattr(self.args, "stage2_recipe", "legacy") == "packed_teacher_forcing":
            return self._packed_generator_loss(
                image_or_video_shape, conditional_dict, clean_latent, viewmats, Ks,
                memory_mask, frame_indices, replay_dict, use_replay, bootstrap_prefix_frames)
        batch, frames = clean_latent.shape[:2]
        prefix = self.memory_frames
        if frames != prefix + self.pred_latent_size or tuple(image_or_video_shape) != tuple(clean_latent.shape):
            raise ValueError("Stage 2 input must contain the configured memory and one prediction chunk")
        if memory_mask is None or memory_mask.shape != (batch, frames):
            raise ValueError("Stage 2 requires a memory mask")
        if not memory_mask[:, :prefix].all() or memory_mask[:, prefix:].any():
            raise ValueError("memory mask must identify only the historical prefix")
        if bootstrap_prefix_frames is not None:
            if (use_replay or replay_dict is None or not 0 <= bootstrap_prefix_frames < prefix
                    or bootstrap_prefix_frames % self.pred_latent_size):
                raise ValueError("bootstrap needs a short aligned prefix and cannot also use replay")
            prefix = bootstrap_prefix_frames
            frames = prefix + self.pred_latent_size
            clean_latent = replay_dict["bootstrap_latent"][:, :frames]
            viewmats = replay_dict["bootstrap_viewmats"][:, :frames]
            Ks = replay_dict["bootstrap_Ks"][:, :frames]
            frame_indices = torch.arange(frames, device=clean_latent.device).expand(batch, -1)
        context = clean_latent[:, :prefix].clone()
        if use_replay:
            context = self._reconstruct_history(
                context, frame_indices, replay_dict, conditional_dict)

        noise = torch.randn_like(clean_latent)
        # Index zero has zero loss weight; BF16 also rounds nearby times onto it.
        index = self._get_timestep(
            1, self.scheduler.num_train_timesteps, batch, frames,
            self.num_frame_per_block, uniform_timestep=False)
        timestep = self.scheduler.timesteps[index].to(device=clean_latent.device, dtype=torch.float32)
        noisy = self.scheduler.add_noise(
            clean_latent.flatten(0, 1), noise.flatten(0, 1), timestep.flatten()
        ).unflatten(0, (batch, frames))

        sigma = torch.rand((batch, prefix // self.pred_latent_size),
                           device=clean_latent.device).repeat_interleave(self.pred_latent_size, dim=1)
        limits = torch.full_like(sigma, self.memory_sigma_max)
        recent = getattr(self.args, "temporal_context_size", 8)
        limits[:, -recent:] = self.recent_sigma_max
        sigma *= limits
        clean_rows = torch.rand((batch, 1), device=sigma.device) < self.clean_memory_prob
        sigma = torch.where(clean_rows, 0, sigma)
        if frame_indices is not None:
            sigma = torch.where(frame_indices[:, :prefix] < self.pred_latent_size, 0, sigma)
        expanded_sigma = sigma[..., None, None, None].to(context.dtype)
        noisy[:, :prefix] = (1 - expanded_sigma) * context + expanded_sigma * noise[:, :prefix]
        timestep[:, :prefix] = (sigma * self.num_train_timestep).to(timestep.dtype)

        viewmats = normalize_viewmats_tensor(viewmats).to(dtype=noisy.dtype)
        Ks = Ks.to(device=noisy.device, dtype=noisy.dtype)
        flow, prediction = self.generator(
            noisy_image_or_video=noisy, conditional_dict=conditional_dict,
            timestep=timestep, viewmats=viewmats, Ks=Ks, memory_prefix_frames=prefix)
        weight = self.scheduler.training_weight(timestep[:, prefix:]).reshape(batch, self.pred_latent_size, 1, 1, 1)
        target = noise[:, prefix:] - clean_latent[:, prefix:]
        loss = flow_matching_loss(flow[:, prefix:], target, weight=weight)
        return loss, {"x0": clean_latent.detach(), "x0_pred": prediction.detach(),
                      "replay": use_replay, "prefix_frames": prefix,
                      "memory_sigma": sigma.mean().detach() if prefix else loss.new_zeros(())}

    def _reconstruct_history(self, context, frame_indices, replay_dict, conditional_dict):
        if replay_dict is None or frame_indices is None:
            raise ValueError("rollout rehearsal requires the preceding chunk's causal window")
        prefix = context.shape[1]
        generated_history = []
        for index in range(replay_dict["replay_latent"].shape[1]):
            previous = replay_dict["replay_latent"][:, index]
            previous_indices = replay_dict["replay_frame_indices"][:, index]
            history = replace_generated_history(
                previous[:, :prefix], previous_indices[:, :prefix], generated_history)
            generated = denoise_memory_chunk(
                self.generator, torch.randn_like(previous[:, prefix:]), history,
                conditional_dict, replay_dict["replay_viewmats"][:, index],
                replay_dict["replay_Ks"][:, index],
                steps=self.replay_steps, shift=self.timestep_shift,
                memory_sigma=self.inference_memory_sigma,
                memory_frame_indices=previous_indices[:, :prefix],
                initial_clean=previous[:, prefix:], start_sigma=self.replay_start_sigma)
            generated_history.append((previous_indices[:, prefix:], generated.to(previous.dtype).detach()))
        return replace_generated_history(context, frame_indices[:, :prefix], generated_history)

    def _packed_generator_loss(self, shape, conditional, clean, cameras, intrinsics,
                               memory_mask, frame_indices, replay, use_replay, bootstrap_prefix):
        batch, frames = clean.shape[:2]
        prefix = self.memory_frames
        target_frames = self.pred_latent_size * self.args.prediction_chunks
        if (tuple(shape) != tuple(clean.shape) or frames != prefix + target_frames
                or memory_mask is None or memory_mask.shape != (batch, frames)
                or not memory_mask[:, :prefix].all() or memory_mask[:, prefix:].any()):
            raise ValueError("packed teacher forcing needs the configured memory and contiguous targets")
        if bootstrap_prefix is not None:
            if (use_replay or replay is None or not 0 <= bootstrap_prefix < prefix
                    or bootstrap_prefix % self.pred_latent_size):
                raise ValueError("invalid packed bootstrap prefix")
            prefix = bootstrap_prefix
            frames = prefix + target_frames
            clean = replay["bootstrap_latent"][:, :frames]
            cameras = replay["bootstrap_viewmats"][:, :frames]
            intrinsics = replay["bootstrap_Ks"][:, :frames]
            frame_indices = torch.arange(frames, device=clean.device).expand(batch, -1)
        context = clean[:, :prefix].clone()
        if use_replay:
            context = self._reconstruct_history(context, frame_indices, replay, conditional)

        noise = torch.randn_like(clean)
        indices = self._get_timestep(
            1, self.scheduler.num_train_timesteps, batch, frames,
            self.num_frame_per_block, uniform_timestep=False)
        timestep = self.scheduler.timesteps[indices].to(device=clean.device, dtype=torch.float32)
        noisy = self.scheduler.add_noise(
            clean.flatten(0, 1), noise.flatten(0, 1), timestep.flatten()).unflatten(0, (batch, frames))
        sigma = torch.rand((batch, prefix // self.pred_latent_size),
                           device=clean.device).repeat_interleave(self.pred_latent_size, dim=1)
        limits = torch.full_like(sigma, self.memory_sigma_max)
        limits[:, -self.args.temporal_context_size:] = self.recent_sigma_max
        sigma *= limits
        clean_rows = torch.rand((batch, 1), device=clean.device) < self.clean_memory_prob
        sigma = torch.where(clean_rows, 0, sigma)
        if frame_indices is not None:
            sigma = torch.where(frame_indices[:, :prefix] < self.pred_latent_size, 0, sigma)
        expanded = sigma[..., None, None, None]
        noisy[:, :prefix] = ((1 - expanded) * context.float()
                            + expanded * noise[:, :prefix].float()).to(clean.dtype)
        timestep[:, :prefix] = sigma * self.num_train_timestep

        clean_sigma = torch.rand((batch, self.args.prediction_chunks),
                                 device=clean.device) * self.args.teacher_context_sigma
        clean_sigma = torch.where(clean_rows, 0, clean_sigma).repeat_interleave(self.pred_latent_size, 1)
        aug_t = torch.cat((sigma, clean_sigma), dim=1) * self.num_train_timestep
        clean_sigma = clean_sigma[..., None, None, None]
        teacher_context = clean.clone()
        teacher_context[:, prefix:] = (
            (1 - clean_sigma) * clean[:, prefix:].float()
            + clean_sigma * torch.randn_like(clean[:, prefix:]).float()).to(clean.dtype)
        cameras = normalize_viewmats_tensor(
            cameras, reference_frames=prefix + self.pred_latent_size).to(dtype=clean.dtype)
        intrinsics = intrinsics.to(device=clean.device, dtype=clean.dtype)
        flow, prediction = self.generator(
            noisy_image_or_video=noisy, conditional_dict=conditional, timestep=timestep,
            viewmats=cameras, Ks=intrinsics, memory_prefix_frames=prefix,
            clean_x=teacher_context, aug_t=aug_t)
        weight = self.scheduler.training_weight(timestep[:, prefix:]).reshape(
            batch, target_frames, 1, 1, 1)
        loss = flow_matching_loss(
            flow[:, prefix:], noise[:, prefix:] - clean[:, prefix:], weight=weight)
        return loss, {
            "x0": clean.detach(), "x0_pred": prediction.detach(), "replay": use_replay,
            "prefix_frames": prefix, "target_frames": target_frames,
            "memory_sigma": sigma.mean().detach() if prefix else loss.new_zeros(()),
        }
