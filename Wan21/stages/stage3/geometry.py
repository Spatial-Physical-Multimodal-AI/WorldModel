"""Calibrated feature transport; depth hypotheses are not ground-truth geometry."""

import torch


def masked_softmax(scores, mask, dim):
    scores = scores.float().masked_fill(~mask, -1e9)
    weights = (scores - scores.amax(dim=dim, keepdim=True)).exp() * mask
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def relative_cameras(source, query):
    return source.float()[:, None] @ torch.linalg.inv(query.float())[:, :, None]


def ray_projection(relative, source_K, query_K, depths, scale, height, width):
    """Return normalized source sampling grids [B,Q,M,D,H,W,2] and frustum masks.

    K uses [0,1] image coordinates; extrinsics are OpenCV world-to-camera.
    A translation requires depth. We retain all candidate depths for learned
    marginalization rather than pretending that pose alone defines a warp.
    """
    device = relative.device
    yy, xx = torch.meshgrid(
        (torch.arange(height, device=device).float() + .5) / height,
        (torch.arange(width, device=device).float() + .5) / width, indexing="ij")
    pixels = torch.stack((xx, yy, torch.ones_like(xx))).flatten(1)
    rays = torch.linalg.inv(query_K.float()) @ pixels
    points = rays[..., None, :] * depths[None, None, None, :, None]
    points = points * scale[:, :, None, None, None]
    xyz = torch.einsum("bqmij,bqjdn->bqmidn", relative[..., :3, :3], points)
    xyz = xyz + relative[..., :3, 3, None, None]
    projected = torch.einsum("bmij,bqmjdn->bqmidn", source_K.float(), xyz)
    z = projected[..., 2, :, :]
    xy = projected[..., :2, :, :] / z.clamp_min(1e-8)[..., None, :, :]
    valid = ((z > 1e-6) & (xy[..., 0, :, :] >= 0) & (xy[..., 0, :, :] <= 1)
             & (xy[..., 1, :, :] >= 0) & (xy[..., 1, :, :] <= 1))
    if not torch.isfinite(xy).all():
        raise FloatingPointError("camera projection overflowed")
    grid = (2 * xy.movedim(-3, -1) - 1).clamp(-2, 2)
    batch, queries, sources, depth_count = z.shape[:4]
    return (grid.reshape(batch, queries, sources, depth_count, height, width, 2),
            valid.reshape(batch, queries, sources, depth_count, height, width))


@torch.no_grad()
def duplicate_multiplicity(features, cameras, intrinsics, allowed, scale):
    """Correct repeated-observation mass using only each query's admissible past."""
    flat = features[:, :, :64].float().flatten(2)
    norm = flat.norm(dim=-1)
    unit = flat / norm[..., None].clamp_min(1e-8)
    cosine = unit @ unit.transpose(1, 2)
    same_content = ((cosine > 1 - 1e-5)
                    & ((norm[:, :, None] - norm[:, None]).abs()
                       <= 1e-3 * torch.maximum(norm[:, :, None], norm[:, None]).clamp_min(1e-8)))
    rotation = cameras[..., :3, :3].float()
    centers = -(rotation.transpose(-1, -2) @ cameras[..., :3, 3, None].float()).squeeze(-1)
    distance = (centers[:, :, None] - centers[:, None]).square().sum(-1)
    rotation_distance = (rotation[:, :, None] - rotation[:, None]).square().sum((-1, -2))
    intrinsic_distance = (intrinsics[:, :, None] - intrinsics[:, None]).abs().amax((-1, -2))
    same = (same_content[:, None]
            & (distance[:, None] <= (scale[:, :, None, None] * 1e-5).square())
            & (rotation_distance[:, None] < 1e-6) & (intrinsic_distance[:, None] < 1e-5))
    return (same & allowed[:, :, None, :]).sum(-1).clamp_min(1).float()
