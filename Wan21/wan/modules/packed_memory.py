"""Geometry-preserving patch packing and leak-free multi-target memory attention."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask


@dataclass
class PackedMemoryTokens:
    values: torch.Tensor
    frames: torch.Tensor
    roles: torch.Tensor
    blocks: torch.Tensor
    positions: torch.Tensor
    target_tokens: int


def pack_memory_tokens(patches, base_frames, prefix_frames, chunk_size,
                       compression_factor, recent_frames, clean_patches=None):
    """Pack [anchor/archive/recent, clean predecessors, noisy targets].

    Only archived spatial patches are pooled. No temporal pooling or future
    observation is used, and the last clean target is never materialized.
    """
    if patches.ndim != 5:
        raise ValueError("patches must have shape (B,D,T,H,W)")
    _, _, frames, height, width = patches.shape
    if (type(chunk_size) is not int or chunk_size < 1
            or not 0 <= base_frames <= prefix_frames < frames
            or any(value % chunk_size for value in (base_frames, prefix_frames, frames))
            or type(compression_factor) is not int or compression_factor < 1
            or height % compression_factor or width % compression_factor
            or recent_frames < chunk_size or recent_frames % chunk_size):
        raise ValueError("invalid packed memory geometry, compression or chunk boundaries")
    if clean_patches is not None and (
            clean_patches.shape != patches.shape or prefix_frames != base_frames):
        raise ValueError("teacher forcing requires matching patches and one base memory prefix")
    values, token_frames, roles, blocks, positions = [], [], [], [], []

    def append(source, start, end, role, factor=1):
        if end <= start:
            return
        part = source[:, :, start:end]
        if factor != 1:
            part = F.avg_pool3d(part, kernel_size=(1, factor, factor),
                               stride=(1, factor, factor))
        _, _, count, h, w = part.shape
        frame = torch.arange(start, end, device=patches.device)
        yy = (torch.arange(h, device=patches.device, dtype=torch.float64) + 0.5) * factor - 0.5
        xx = (torch.arange(w, device=patches.device, dtype=torch.float64) + 0.5) * factor - 0.5
        tt, y, x = torch.meshgrid(frame.double(), yy, xx, indexing="ij")
        mapping = frame.repeat_interleave(h * w)
        values.append(part.flatten(2).transpose(1, 2))
        token_frames.append(mapping)
        roles.append(torch.full_like(mapping, role))
        blocks.append((mapping - base_frames) // chunk_size)
        positions.append(torch.stack((tt, y, x), dim=-1).reshape(count * h * w, 3))

    anchor_end = min(chunk_size, base_frames)
    archive_end = max(anchor_end, base_frames - recent_frames)
    append(patches, 0, anchor_end, 0)
    append(patches, anchor_end, archive_end, 0, compression_factor)
    append(patches, archive_end, base_frames, 0)
    if clean_patches is None:
        append(patches, base_frames, prefix_frames, 1)
    else:
        append(clean_patches, prefix_frames, frames - chunk_size, 1)
    append(patches, prefix_frames, frames, 2)
    return PackedMemoryTokens(
        torch.cat(values, dim=1), torch.cat(token_frames), torch.cat(roles),
        torch.cat(blocks), torch.cat(positions),
        (frames - prefix_frames) * height * width,
    )


def packed_mask_function(roles, blocks):
    """Clean states cannot read noisy/future states, including indirectly."""
    def mask(batch, head, query, key):
        qr, kr = roles[query], roles[key]
        qb, kb = blocks[query], blocks[key]
        memory = (qr >= 0) & (kr == 0)
        clean = (qr == 1) & (kr == 1) & (kb <= qb)
        noisy = (qr == 2) & (((kr == 1) & (kb < qb)) | ((kr == 2) & (kb == qb)))
        return memory | clean | noisy | (query == key)
    return mask


def packed_block_mask(tokens):
    length = tokens.roles.numel()
    padded = math.ceil(length / 128) * 128
    roles = F.pad(tokens.roles, (0, padded - length), value=-1)
    blocks = F.pad(tokens.blocks, (0, padded - length), value=-1)
    return create_block_mask(
        packed_mask_function(roles, blocks), B=None, H=None,
        Q_LEN=padded, KV_LEN=padded, device=tokens.values.device, _compile=False,
    )


def packed_rotary_frequencies(positions, frequencies):
    half_dim = frequencies.shape[1]
    spatial = half_dim // 3
    sizes = [half_dim - 2 * spatial, spatial, spatial]
    axes = frequencies[1].angle().split(sizes)
    angles = torch.cat([positions[:, index:index + 1] * axis
                        for index, axis in enumerate(axes)], dim=-1)
    return torch.polar(torch.ones_like(angles), angles)


def packed_rope_apply(values, frequencies):
    if frequencies.shape != (values.shape[1], values.shape[-1] // 2):
        raise ValueError("packed rotary frequencies must match the token sequence")
    complex_values = torch.view_as_complex(
        values.double().reshape(*values.shape[:-1], -1, 2))
    return torch.view_as_real(
        complex_values * frequencies[None, :, None]).flatten(-2).type_as(values)
