"""Shared finite-step continuation used for training replay and deployment."""

import torch

from wan_utils.scheduler import FlowMatchScheduler
from wan_utils.camera_trajectory import normalize_viewmats_tensor


def replace_generated_history(memory, frame_indices, generated_history):
    for indices, generated in generated_history:
        offsets = frame_indices - indices[:, :1]
        present = (offsets >= 0) & (offsets < generated.shape[1])
        gather = offsets.clamp(0, generated.shape[1] - 1)[..., None, None, None]
        replacement = generated.gather(1, gather.expand(-1, -1, *generated.shape[2:]))
        memory = torch.where(present[..., None, None, None], replacement, memory)
    return memory


@torch.no_grad()
def denoise_memory_chunk(generator, noise, memory, conditional_dict, viewmats, Ks,
                         steps=30, shift=5.0, memory_sigma=0.03,
                         unconditional_dict=None, guidance_scale=1.0,
                         memory_frame_indices=None):
    if steps < 1 or not 0 <= memory_sigma < 1:
        raise ValueError("sampling steps must be positive and memory_sigma must be in [0,1)")
    if noise.ndim != 5 or memory.shape[0] != noise.shape[0] or memory.shape[2:] != noise.shape[2:]:
        raise ValueError("memory and noise must have matching (B,T,C,H,W) dimensions")
    prefix = memory.shape[1]
    frames = prefix + noise.shape[1]
    if viewmats.shape[:2] != (noise.shape[0], frames) or Ks.shape[:2] != (noise.shape[0], frames):
        raise ValueError("camera frames do not match the memory plus prediction window")
    if memory_frame_indices is not None and memory_frame_indices.shape != memory.shape[:2]:
        raise ValueError("memory frame indices must match the historical prefix")
    viewmats = normalize_viewmats_tensor(viewmats.to(noise.device)).to(dtype=noise.dtype)
    Ks = Ks.to(device=noise.device, dtype=noise.dtype)
    scheduler = FlowMatchScheduler(num_inference_steps=steps, shift=shift,
                                   sigma_min=0.0, extra_one_step=True)
    sigmas = torch.cat((scheduler.sigmas, torch.zeros(1))).to(noise.device)
    context_sigma = torch.full(memory.shape[:2], memory_sigma, device=noise.device)
    if memory_frame_indices is not None:
        context_sigma = torch.where(memory_frame_indices < noise.shape[1], 0, context_sigma)
    expanded_sigma = context_sigma[..., None, None, None].to(memory.dtype)
    memory_noisy = (1 - expanded_sigma) * memory + expanded_sigma * torch.randn_like(memory)
    x = noise
    for index in range(steps):
        timestep = torch.full((noise.shape[0], frames), memory_sigma * 1000,
                              device=noise.device, dtype=torch.float32)
        timestep[:, :prefix] = (context_sigma * 1000).to(timestep.dtype)
        timestep[:, prefix:] = sigmas[index] * 1000
        window = torch.cat((memory_noisy, x), dim=1)
        flow, _ = generator(
            noisy_image_or_video=window, conditional_dict=conditional_dict,
            timestep=timestep, viewmats=viewmats, Ks=Ks, memory_prefix_frames=prefix)
        flow = flow[:, prefix:]
        if unconditional_dict is not None and guidance_scale != 1:
            uncond, _ = generator(
                noisy_image_or_video=window, conditional_dict=unconditional_dict,
                timestep=timestep, viewmats=viewmats, Ks=Ks, memory_prefix_frames=prefix)
            flow = uncond[:, prefix:] + guidance_scale * (flow - uncond[:, prefix:])
        x = x + (sigmas[index + 1] - sigmas[index]).to(x.dtype) * flow
        if not torch.isfinite(x).all():
            raise RuntimeError(f"non-finite continuation at denoising step {index}")
    return x
