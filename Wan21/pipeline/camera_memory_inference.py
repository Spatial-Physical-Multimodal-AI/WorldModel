"""Autoregressive continuation with the same complementary memory used in training."""

import time

import numpy as np
import torch

from wan_utils.complementary_memory import ComplementaryMemoryBank
from wan_utils.camera_trajectory import normalize_viewmats, normalize_viewmats_tensor
from wan_utils.memory import make_points_local, select_memory_window
from wan_utils.memory_sampling import denoise_memory_chunk
from wan_utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class CameraMemoryInferencePipeline(torch.nn.Module):
    def __init__(self, args, device, generator=None, text_encoder=None, vae=None, need_vae=True):
        super().__init__()
        self.args = args
        self.device = device
        self.generator = (WanDiffusionWrapper(**args.model_kwargs, is_causal=True)
                          if generator is None else generator)
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = (WanVAEWrapper() if vae is None else vae) if need_vae else None
        self.chunk_size = args.pred_latent_size
        if self.chunk_size != args.num_frame_per_block:
            raise ValueError("prediction chunks must match the model's attention blocks")
        self.generator.model.num_frame_per_block = self.chunk_size
        self.strategy = args.memory_strategy
        self.packed = getattr(args, "stage2_recipe", "legacy") == "packed_teacher_forcing"
        self.refresh_chunks = getattr(args, "prediction_chunks", 1) if self.packed else 1
        if self.packed and (self.strategy != "complementary" or self.refresh_chunks < 1):
            raise ValueError("packed memory inference requires complementary memory and positive refresh chunks")
        if self.strategy not in ("complementary", "fov", "recent"):
            raise ValueError(f"unknown memory strategy: {self.strategy}")
        self.points_local = make_points_local() if self.strategy == "fov" else None
        self.last_chunk0_latency = None
        self.last_memory_indices = []
        self.max_stored_frames = 0
        self.max_window_frames = 0

    @torch.no_grad()
    def inference(self, noise, text_prompts, initial_latent=None, return_latents=False,
                  start_frame_index=0, return_video=True, viewmats=None, Ks=None):
        if noise.ndim != 5 or noise.shape[0] != 1 or len(text_prompts) != 1:
            raise ValueError("streaming memory inference requires one (1,T,C,H,W) sample")
        if start_frame_index != 0:
            raise ValueError("provide the complete seed prefix, not a shifted start_frame_index")
        seed_frames = 0 if initial_latent is None else initial_latent.shape[1]
        if (noise.shape[1] == 0 or noise.shape[1] % self.chunk_size
                or seed_frames % self.chunk_size):
            raise ValueError("generated and seed latent lengths must be positive whole prediction chunks")
        if initial_latent is not None and (
                initial_latent.shape[0] != 1 or initial_latent.shape[2:] != noise.shape[2:]):
            raise ValueError("seed and noise spatial/channel dimensions must match")
        total = seed_frames + noise.shape[1]
        if viewmats is None or Ks is None or viewmats.shape != (1, total, 4, 4) or Ks.shape != (1, total, 3, 3):
            raise ValueError("memory inference requires one camera and intrinsic matrix per output latent")
        if not torch.isfinite(viewmats).all() or not torch.isfinite(Ks).all():
            raise ValueError("camera controls must be finite")
        if return_video and self.vae is None:
            raise ValueError("video decoding requires a VAE")
        dtype = next(self.generator.parameters()).dtype
        cameras = viewmats[0].detach().float().cpu().numpy()
        intrinsics = Ks.detach().float().cpu()
        conditional = self.text_encoder(text_prompts=text_prompts)
        unconditional = (self.text_encoder(text_prompts=[self.args.negative_prompt])
                         if self.args.guidance_scale != 1 else None)
        bank = ComplementaryMemoryBank(
            self.args.memory_frames, self.args.temporal_context_size, self.chunk_size,
            self.args.memory_bank_capacity, self.args.memory_ridge)
        latent_chunks, video_chunks = [], []
        self.last_memory_indices = []
        self.max_stored_frames = 0
        self.max_window_frames = 0
        self.last_chunk0_latency = None
        base_indices, base_memory, macro_cameras, macro_intrinsics = [], None, None, None
        refresh_start = seed_frames

        def append(chunk, start):
            cpu_chunk = chunk.detach().to(device="cpu", dtype=torch.float16)
            latent_chunks.append(cpu_chunk)
            if self.strategy == "complementary":
                bank.append(cpu_chunk[0].numpy(), cameras[start:start + self.chunk_size])
                self.max_stored_frames = max(self.max_stored_frames, bank.stored_frames)
            if return_video:
                pixels = self.vae.decode_to_pixel(chunk.to(self.device, dtype=dtype), use_cache=True)
                if not torch.isfinite(pixels).all():
                    raise FloatingPointError("non-finite VAE output")
                video_chunks.append(((pixels.float() + 1) / 2).clamp(0, 1).cpu())

        if self.vae is not None:
            self.vae.model.clear_cache()
        try:
            for start in range(0, seed_frames, self.chunk_size):
                append(initial_latent[:, start:start + self.chunk_size], start)
            for start in range(seed_frames, total, self.chunk_size):
                started = time.perf_counter()
                query = cameras[start:start + self.chunk_size]
                refresh = (start - seed_frames) % (self.refresh_chunks * self.chunk_size) == 0
                if self.packed and not refresh:
                    indices = base_indices + list(range(refresh_start, start))
                    generated = torch.cat(latent_chunks, dim=1)[:, refresh_start:start]
                    memory = torch.cat((base_memory, generated), dim=1)
                elif self.strategy == "complementary":
                    selected = bank.select(query)
                    indices = [index for item in selected
                               for index in range(item.start, item.start + self.chunk_size)]
                    memory = (torch.from_numpy(np.concatenate([item.latents for item in selected]))[None]
                              if selected else noise[:, :0].cpu())
                else:
                    indices = (select_memory_window(
                        normalize_viewmats(cameras[:start + self.chunk_size]),
                        start, self.args.memory_frames,
                        self.args.temporal_context_size, self.chunk_size, self.points_local
                    )[:-self.chunk_size] if self.strategy == "fov"
                               else list(range(max(0, start - self.args.memory_frames), start)))
                    memory = (torch.cat(latent_chunks, dim=1)[:, indices]
                              if latent_chunks else noise[:, :0].cpu())
                    self.max_stored_frames = start
                budget = self.args.memory_frames + (self.refresh_chunks - 1) * self.chunk_size
                if (len(indices) > budget or len(indices) != len(set(indices))
                        or any(index >= start for index in indices)):
                    raise RuntimeError("inference memory must be bounded and strictly historical")
                self.last_memory_indices.append(indices)
                window = indices + list(range(start, start + self.chunk_size))
                self.max_window_frames = max(self.max_window_frames, len(window))
                sampler_kwargs = {}
                if self.packed:
                    if refresh:
                        refresh_start = start
                        base_indices, base_memory = list(indices), memory
                        macro_end = min(total, start + self.refresh_chunks * self.chunk_size)
                        macro_window = indices + list(range(start, macro_end))
                        macro_cameras = normalize_viewmats_tensor(
                            torch.from_numpy(cameras[macro_window])[None],
                            reference_frames=len(indices) + self.chunk_size)
                        macro_intrinsics = intrinsics[:, macro_window]
                    window_cameras = macro_cameras[:, :len(window)]
                    window_intrinsics = macro_intrinsics[:, :len(window)]
                    sampler_kwargs = {
                        "memory_base_frames": len(base_indices), "camera_window_normalized": True,
                    }
                else:
                    window_cameras = torch.from_numpy(cameras[window])[None]
                    window_intrinsics = intrinsics[:, window]
                chunk = denoise_memory_chunk(
                    self.generator,
                    noise[:, start - seed_frames:start - seed_frames + self.chunk_size].to(self.device, dtype=dtype),
                    memory.to(self.device, dtype=dtype), conditional,
                    window_cameras.to(self.device), window_intrinsics.to(self.device),
                    steps=self.args.sampling_steps, shift=self.args.timestep_shift,
                    memory_sigma=self.args.inference_memory_sigma,
                    unconditional_dict=unconditional, guidance_scale=self.args.guidance_scale,
                    memory_frame_indices=torch.tensor([indices], device=self.device, dtype=torch.long),
                    **sampler_kwargs)
                if self.last_chunk0_latency is None:
                    if chunk.is_cuda:
                        torch.cuda.synchronize(chunk.device)
                    self.last_chunk0_latency = time.perf_counter() - started
                append(chunk, start)
        finally:
            if self.vae is not None:
                self.vae.model.clear_cache()
        latents = torch.cat(latent_chunks, dim=1)
        video = torch.cat(video_chunks, dim=1) if return_video else None
        if video is not None and video.shape[1] != 4 * total - 3:
            raise RuntimeError(f"streaming VAE returned {video.shape[1]} frames, expected {4 * total - 3}")
        return (video, latents) if return_latents else video
