"""Strict generator checkpoint loading shared by memory training and inference."""

from collections.abc import Mapping
from pathlib import Path

import torch


def load_generator_checkpoint(generator, path, use_ema=False, expected_config=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"generator checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"{path}: checkpoint must contain a state dictionary")
    if expected_config is not None:
        saved = checkpoint.get("config")
        expected_recipe = expected_config.get("stage2_recipe", "legacy")
        saved_recipe = saved.get("stage2_recipe", "legacy") if isinstance(saved, Mapping) else "legacy"
        if expected_recipe != saved_recipe:
            raise ValueError(f"{path}: checkpoint recipe {saved_recipe!r} != requested {expected_recipe!r}")
        if expected_recipe == "packed_teacher_forcing":
            for name in ("prediction_chunks", "num_frame_per_block", "pred_latent_size",
                         "memory_frames", "temporal_context_size", "memory_strategy",
                         "memory_bank_capacity", "memory_ridge"):
                if saved.get(name) != expected_config.get(name):
                    raise ValueError(f"{path}: packed inference setting differs from training: {name}")
            for name in ("packed_memory", "memory_compression_factor", "memory_recent_frames"):
                if saved.get("model_kwargs", {}).get(name) != expected_config.get("model_kwargs", {}).get(name):
                    raise ValueError(f"{path}: packed model setting differs from training: {name}")
    if use_ema is None:
        use_ema = "generator_ema" in checkpoint
        print(f"[Checkpoint] Preferred EMA selection: {'EMA' if use_ema else 'raw (EMA unavailable)'}",
              flush=True)
    if use_ema:
        if "generator_ema" not in checkpoint:
            raise ValueError(f"{path}: requested EMA weights are missing")
        state = checkpoint["generator_ema"]
    else:
        state = checkpoint.get("generator", checkpoint.get("model", checkpoint))
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"{path}: empty or invalid generator state")
    cleaned = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"{path}: generator state must map parameter names to tensors")
        for prefix in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod."):
            name = name.replace(prefix, "")
        if name in cleaned:
            raise ValueError(f"{path}: duplicate parameter after key normalization: {name}")
        cleaned[name] = value
    generator.load_state_dict(cleaned, strict=True)
    return checkpoint
