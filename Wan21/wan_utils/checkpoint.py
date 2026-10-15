"""Strict generator checkpoint loading shared by memory training and inference."""

from collections.abc import Mapping
from pathlib import Path

import torch


def load_generator_checkpoint(generator, path, use_ema=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"generator checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"{path}: checkpoint must contain a state dictionary")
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
