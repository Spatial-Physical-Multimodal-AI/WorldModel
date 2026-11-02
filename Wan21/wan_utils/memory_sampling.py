"""Shared finite-step continuation used for training replay and deployment."""

import math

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
                         steps=30, shift=5.0, memory_sigma=0.0,
                         unconditional_dict=None, guidance_scale=1.0,
                         memory_frame_indices=None, initial_clean=None, start_sigma=1.0,
                         memory_base_frames=None, camera_window_normalized=False):
    """Sample a new chunk, or reconstruct paired past data from a physical start sigma."""
    if type(steps) is not int or steps < 1 or not 0 <= memory_sigma < 1:
        raise ValueError("sampling steps must be positive and memory_sigma must be in [0,1)")
    if not math.isfinite(shift) or shift <= 0 or not math.isfinite(guidance_scale) or guidance_scale <= 0:
        raise ValueError("sampling shift and guidance scale must be finite and positive")
    if not math.isfinite(start_sigma) or not 0 < start_sigma <= 1:
        raise ValueError("start_sigma must be finite and in (0,1]")
    if noise.ndim != 5 or memory.shape[0] != noise.shape[0] or memory.shape[2:] != noise.shape[2:]:
        raise ValueError("memory and noise must have matching (B,T,C,H,W) dimensions")
    if initial_clean is None:
        if start_sigma != 1:
            raise ValueError("partial denoising requires its paired initial_clean history")
    elif (initial_clean.shape != noise.shape or initial_clean.device != noise.device
          or start_sigma == 1):
        raise ValueError("paired reconstruction requires matching initial_clean and start_sigma < 1")
    prefix = memory.shape[1]
    frames = prefix + noise.shape[1]
    if viewmats.shape[:2] != (noise.shape[0], frames) or Ks.shape[:2] != (noise.shape[0], frames):
        raise ValueError("camera frames do not match the memory plus prediction window")
    if memory_frame_indices is not None and memory_frame_indices.shape != memory.shape[:2]:
        raise ValueError("memory frame indices must match the historical prefix")
    if memory_base_frames is not None and not 0 <= memory_base_frames <= prefix:
        raise ValueError("base memory must be contained in the historical prefix")
    if type(camera_window_normalized) is not bool:
        raise ValueError("camera_window_normalized must be a boolean")
    viewmats = viewmats.to(noise.device)
    if not camera_window_normalized:
        viewmats = normalize_viewmats_tensor(viewmats)
    elif not torch.isfinite(viewmats).all():
        raise ValueError("normalized camera window must be finite")
    viewmats = viewmats.to(dtype=noise.dtype)
    Ks = Ks.to(device=noise.device, dtype=noise.dtype)
    memory_kwargs = {} if memory_base_frames is None else {"memory_base_frames": memory_base_frames}
    # Invert the time shift so start_sigma denotes the actual corruption, not pre-shift time.
    sigma_max = start_sigma / (shift - (shift - 1) * start_sigma)
    scheduler = FlowMatchScheduler(num_inference_steps=steps, shift=shift, sigma_max=sigma_max,
                                   sigma_min=0.0, extra_one_step=True)
    sigmas = torch.cat((scheduler.sigmas, torch.zeros(1))).to(noise.device)
    context_sigma = torch.full(memory.shape[:2], memory_sigma, device=noise.device)
    if memory_frame_indices is not None:
        context_sigma = torch.where(memory_frame_indices < noise.shape[1], 0, context_sigma)
    expanded_sigma = context_sigma[..., None, None, None]
    memory_noisy = memory
    if memory_sigma:
        memory_noisy = ((1 - expanded_sigma) * memory.float()
                        + expanded_sigma * torch.randn_like(memory)).to(memory.dtype)
    # Keep solver state/CFG in FP32; only neural-network inputs use model precision.
    x = noise.float()
    if initial_clean is not None:
        x = (1 - sigmas[0]) * initial_clean.float() + sigmas[0] * x
    for index in range(steps):
        timestep = torch.full((noise.shape[0], frames), memory_sigma * 1000,
                              device=noise.device, dtype=torch.float32)
        timestep[:, :prefix] = (context_sigma * 1000).to(timestep.dtype)
        timestep[:, prefix:] = sigmas[index] * 1000
        window = torch.cat((memory_noisy, x.to(noise.dtype)), dim=1)
        flow, _ = generator(
            noisy_image_or_video=window, conditional_dict=conditional_dict,
            timestep=timestep, viewmats=viewmats, Ks=Ks, memory_prefix_frames=prefix,
            **memory_kwargs)
        flow = flow[:, prefix:].float()
        if unconditional_dict is not None and guidance_scale != 1:
            uncond, _ = generator(
                noisy_image_or_video=window, conditional_dict=unconditional_dict,
                timestep=timestep, viewmats=viewmats, Ks=Ks, memory_prefix_frames=prefix,
                **memory_kwargs)
            uncond = uncond[:, prefix:].float()
            flow = uncond + guidance_scale * (flow - uncond)
        x = x + (sigmas[index + 1] - sigmas[index]) * flow
        if not torch.isfinite(x).all():
            raise RuntimeError(f"non-finite continuation at denoising step {index}")
    return x
