"""Short-clip inference using exactly the teacher-forcing conditional graph."""

import torch

from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan_utils.camera_trajectory import normalize_viewmats_tensor
from wan_utils.scheduler import FlowMatchScheduler


@torch.no_grad()
def sample_chunk(generator, noise, history, conditional, cameras, intrinsics,
                 steps=30, shift=5.0, unconditional=None, guidance=1.0, extra=None,
                 sampler="euler"):
    if steps < 1 or shift <= 0 or guidance <= 0:
        raise ValueError("sampling steps, shift and guidance must be positive")
    prefix = history.shape[1]
    if sampler == "unipc":
        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000, solver_order=2, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=noise.device, shift=shift)
        timesteps = scheduler.timesteps
        state = noise
    elif sampler == "euler":
        scheduler = FlowMatchScheduler(
            num_inference_steps=steps, shift=shift, sigma_min=0, extra_one_step=True)
        sigmas = torch.cat((scheduler.sigmas, torch.zeros(1))).to(noise.device)
        timesteps = 1000 * sigmas[:-1]
        state = noise.float()
    else:
        raise ValueError(f"unknown sampling solver: {sampler}")
    clean_context = torch.cat((history, torch.zeros_like(noise)), dim=1)
    for index, timestep in enumerate(timesteps):
        window = torch.cat((history, state.to(noise.dtype)), dim=1)
        times = torch.zeros(window.shape[:2], device=noise.device, dtype=torch.float32)
        times[:, prefix:] = timestep
        kwargs = dict(noisy_image_or_video=window, timestep=times, clean_x=clean_context,
                      viewmats=cameras.to(noise.dtype), Ks=intrinsics.to(noise.dtype))
        kwargs.update(extra or {})
        flow, _ = generator(conditional_dict=conditional, **kwargs)
        flow = flow[:, prefix:].float()
        if unconditional is not None and guidance != 1:
            other, _ = generator(conditional_dict=unconditional, **kwargs)
            flow = other[:, prefix:].float() + guidance * (flow - other[:, prefix:].float())
        if sampler == "unipc":
            state = scheduler.step(flow, timestep, state, return_dict=False)[0]
        else:
            state = state + (sigmas[index + 1] - sigmas[index]) * flow
        if not torch.isfinite(state).all():
            raise FloatingPointError("non-finite autoregressive denoising state")
    return state


@torch.no_grad()
def sample_short_video(generator, noise, conditional, cameras, intrinsics,
                       steps=50, shift=5.0, unconditional=None, guidance=3.0,
                       sampler="unipc"):
    if noise.ndim != 5 or noise.shape[1] != 20:
        raise ValueError("short Stage2 inference generates exactly 20 latent frames")
    if guidance != 1 and unconditional is None:
        raise ValueError("short Stage2 CFG requires unconditional text conditioning")
    cameras = normalize_viewmats_tensor(cameras)
    chunks = []
    for start in range(0, 20, 4):
        history = torch.cat(chunks, 1).to(noise.dtype) if chunks else noise[:, :0]
        chunk = sample_chunk(
            generator, noise[:, start:start + 4], history, conditional,
            cameras[:, :start + 4], intrinsics[:, :start + 4],
            steps, shift, unconditional, guidance, sampler=sampler)
        chunks.append(chunk)
    return torch.cat(chunks, 1)
