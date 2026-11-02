"""Five-target clean-context teacher forcing with the original causal Wan backbone."""

import torch

from algorithms.flow_matching import flow_matching_loss
from wan_utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder


class ShortCausalModel(torch.nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.generator = WanDiffusionWrapper(**config.model_kwargs, is_causal=True)
        self.generator.model.num_frame_per_block = config.num_frame_per_block
        self.generator.requires_grad_(True)
        if config.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
        self.text_encoder = WanTextEncoder().requires_grad_(False)
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def loss(self, batch, conditional, step):
        clean = batch["clean_latent"]
        batch_size, frames = clean.shape[:2]
        if frames != self.config.clip_frames:
            raise ValueError("Stage2 received a non-short training window")
        noise = torch.randn(clean.shape, dtype=clean.dtype).to(clean.device)
        indices = torch.randint(20, 980, (batch_size, frames), device=clean.device)
        indices = indices.reshape(batch_size, -1, 4)[:, :, :1].expand(-1, -1, 4).reshape(batch_size, frames)
        times = self.scheduler.timesteps[indices].float()
        sigma = self.scheduler.sigmas.to(clean.device)[indices].to(clean.dtype)[..., None, None, None]
        noisy = (1 - sigma) * clean + sigma * noise
        flow, _ = self.generator(
            noisy_image_or_video=noisy, conditional_dict=conditional, timestep=times,
            clean_x=clean, viewmats=batch["viewmats"].to(clean.dtype), Ks=batch["Ks"].to(clean.dtype))
        weight = self.scheduler.training_weight(times).reshape(batch_size, frames, 1, 1, 1)
        loss = flow_matching_loss(flow, noise - clean, weight=weight)
        return loss, {"fm_loss": loss.detach(), "supervised_latents": frames,
                      "crop_start": batch["crop_start"].float().mean()}
