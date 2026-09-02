"""Camera-controlled **memory** causal diffusion model (Stage 2 long-horizon).

Subclasses :class:`CameraCausalDiffusion` and only overrides ``generator_loss`` to add
the WorldPlay-style memory conditioning:

  * the input window is ``[memory_frames + pred_latent_size]`` latent frames, where the
    first ``memory_frames`` are **memory/context** (FOV + temporal dual-recall selected)
    and the last ``pred_latent_size`` are the **current chunk** being predicted;
  * memory frames are noised with a *heavy* noise schedule
    ``[memory_timestep_min, memory_timestep_max]`` (WorldPlay-style: ``randint(500, 985)``
    so the model learns to recall imperfect / hallucinated memory rather than depending on
    clean ground-truth context), while the current chunk uses the normal flow-matching
    schedule;
  * the flow-matching loss is masked to the current chunk only (memory is context, not
    a regression target).

The generator itself is unchanged (single causal forward pass, no teacher forcing).
"""

from typing import Optional, Tuple
import torch

from model.camera_diffusion import CameraCausalDiffusion
from algorithms.flow_matching import flow_matching_loss


class CameraMemoryDiffusion(CameraCausalDiffusion):
    def __init__(self, args, device):
        super().__init__(args, device)
        # Memory frames get *heavy* noise (WorldPlay randint(500,985)) so the model
        # learns to recall memory from semantics instead of relying on clean ground-truth
        # context. Current chunk uses the full schedule. Override via config if desired.
        self.memory_timestep_min = getattr(args, "memory_timestep_min", 500)
        self.memory_timestep_max = getattr(args, "memory_timestep_max", 985)

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None,
        viewmats: Optional[torch.Tensor] = None,
        Ks: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        noise = torch.randn_like(clean_latent)
        batch_size, num_frame = image_or_video_shape[:2]

        index = self._get_timestep(
            0,
            self.scheduler.num_train_timesteps,
            batch_size,
            num_frame,
            self.num_frame_per_block,
            uniform_timestep=False,
        )
        timestep = self.scheduler.timesteps[index].to(dtype=self.dtype, device=self.device)

        # Force memory/context frames to a heavy-noise schedule (WorldPlay memory recall).
        # memory_mask: True = memory frame, False = current chunk.
        if memory_mask is not None:
            mem_index = self._get_timestep(
                self.memory_timestep_min,
                self.memory_timestep_max,
                batch_size,
                num_frame,
                self.num_frame_per_block,
                uniform_timestep=False,
            )
            mem_timestep = self.scheduler.timesteps[mem_index].to(
                dtype=self.dtype, device=self.device)
            timestep = torch.where(memory_mask, mem_timestep, timestep)

        noisy_latents = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, (batch_size, num_frame))
        training_target = self.scheduler.training_target(clean_latent, noise, timestep)

        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latents,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=None,
            aug_t=None,
            viewmats=viewmats,
            Ks=Ks,
        )
        weight = self.scheduler.training_weight(timestep).unflatten(0, (batch_size, num_frame))
        weight = weight.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        if memory_mask is not None:
            # loss only on the current chunk (last pred_latent_size frames)
            loss_mask = (~memory_mask).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            loss = flow_matching_loss(
                flow_pred, training_target, weight=weight, mask=loss_mask)
        else:
            loss = flow_matching_loss(flow_pred, training_target, weight=weight)

        return loss, {"x0": clean_latent.detach(), "x0_pred": x0_pred.detach()}
