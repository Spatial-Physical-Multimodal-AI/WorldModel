"""GeoRecall: learned multiscale features and depth/view-factorized recall."""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from stages.stage3.geometry import duplicate_multiplicity, masked_softmax, ray_projection, relative_cameras


class ObservationEncoder(nn.Module):
    """Keep an invertible fine stream; learn residual detail and coarse structure."""
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(
            nn.GroupNorm(8, 64), nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)
        self.coarse = nn.Sequential(
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64),
            nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1))

    def forward(self, latent):
        batch, frames, channels, height, width = latent.shape
        if channels != 16 or height % 2 or width % 2:
            raise ValueError("GeoRecall requires even spatial dimensions and 16 VAE channels")
        patches = F.pixel_unshuffle(latent.flatten(0, 1), 2)
        fine = patches + self.detail(patches)
        coarse = self.coarse(fine)
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((fine, coarse), dim=1).reshape(batch, frames, 128, height // 2, width // 2)


class GeometryRecall(nn.Module):
    def __init__(self, depth_samples=8, source_chunk_size=8, activation_checkpointing=True):
        super().__init__()
        if type(depth_samples) is not int or depth_samples < 2 or source_chunk_size < 1:
            raise ValueError("invalid depth/source transport budget")
        self.depth_samples = depth_samples
        self.source_chunk_size = source_chunk_size
        self.activation_checkpointing = activation_checkpointing
        self.encoder = ObservationEncoder()
        self.query_projection = nn.Conv2d(128, 128, 1)
        self.geometry_bias = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.geometry_bias[-1].weight)
        nn.init.zeros_(self.geometry_bias[-1].bias)
        self.pose_value = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 128 * 4))
        nn.init.zeros_(self.pose_value[-1].weight)
        nn.init.zeros_(self.pose_value[-1].bias)
        self.value_basis = nn.Parameter(torch.randn(4, 128) / math.sqrt(128))
        self.log_temperature = nn.Parameter(torch.tensor([math.log(4.0)]))
        self.readout = nn.Conv2d(128, 64, 1)
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.bias.zero_()
            self.readout.weight[:, :64, 0, 0].copy_(torch.eye(64))

    def encode(self, latent):
        return self.encoder(latent)

    def _transport(self, source, query, relative, source_K, query_K, scale, allowed, age, sigma):
        batch, sources, channels, height, width = source.shape
        queries = query.shape[1]
        depths = torch.logspace(math.log10(.02), 1, self.depth_samples, device=source.device)
        grid, valid = ray_projection(relative, source_K, query_K, depths, scale, height, width)
        valid = valid & allowed[..., None, None, None]
        sample_grid = grid.permute(0, 2, 1, 3, 4, 5, 6).reshape(
            batch * sources, queries * self.depth_samples * height, width, 2)
        sampled = F.grid_sample(
            source.flatten(0, 1).float(), sample_grid, align_corners=False, padding_mode="border")
        sampled = sampled.reshape(batch, sources, channels, queries, self.depth_samples, height, width)
        sampled = sampled.permute(0, 3, 1, 4, 2, 5, 6)
        similarity = (F.normalize(sampled, dim=4)
                      * F.normalize(query.float(), dim=2)[:, :, None, None]).sum(4)
        identity = torch.eye(3, device=source.device)
        rotation = relative[..., :3, :3] - identity
        translation = relative[..., :3, 3] / scale[:, :, None, None]
        pose = torch.cat((rotation.flatten(-2), translation, age[..., None]), dim=-1)
        pose = pose[..., None, :].expand(-1, -1, -1, self.depth_samples, -1)
        log_depth = depths.log()[None, None, None, :, None].expand(batch, queries, sources, -1, -1)
        learned = self.geometry_bias(torch.cat((pose, log_depth), -1).to(query.dtype)).squeeze(-1).float()
        prior = -4 * translation.square().sum(-1) - rotation.square().sum((-1, -2))
        scores = ((1 - sigma.float()).square()[:, :, None, None, None, None]
                  * self.log_temperature.exp().clamp(1, 20) * similarity
                  + learned[..., None, None] + prior[..., None, None, None])
        depth_weights = masked_softmax(scores, valid, dim=3)
        feature = (depth_weights[..., None, :, :] * sampled).sum(3).to(source.dtype)
        pose_features = torch.cat((rotation.flatten(-2), translation), -1).to(query.dtype)
        transform = self.pose_value(pose_features).reshape(batch, queries, sources, channels, 4)
        projected = torch.einsum("rc,bqschw->bqsrhw", self.value_basis, feature)
        feature = feature + torch.einsum("bqscr,bqsrhw->bqschw", transform, projected)
        evidence = (torch.logsumexp(scores.masked_fill(~valid, -1e9), dim=3)
                    - valid.sum(3).clamp_min(1).float().log())
        entropy = -(depth_weights * depth_weights.clamp_min(1e-12).log()).sum(3)
        return feature, evidence, valid.any(3), entropy

    def retrieve(self, encoded, query_latent, source_cameras, source_K, query_cameras, query_K,
                 source_ids, source_valid, cutoffs, sigma):
        batch, queries, _, height, width = query_latent.shape
        sources = encoded.shape[1]
        if (encoded.shape[:1] != (batch,) or encoded.shape[2:] != (128, height // 2, width // 2)
                or source_cameras.shape != (batch, sources, 4, 4)
                or query_cameras.shape != (batch, queries, 4, 4)
                or source_K.shape != (batch, sources, 3, 3) or query_K.shape != (batch, queries, 3, 3)
                or source_ids.shape != (batch, sources) or source_valid.shape != (batch, sources)
                or cutoffs.shape != (batch, queries) or sigma.shape != (batch, queries)):
            raise ValueError("inconsistent geometry-memory shapes")
        if source_valid.dtype != torch.bool or not torch.isfinite(query_latent).all() \
                or not torch.isfinite(encoded).all():
            raise ValueError("memory features must be finite and source_valid must be boolean")
        for name, value in (("source cameras", source_cameras), ("query cameras", query_cameras),
                            ("source intrinsics", source_K), ("query intrinsics", query_K)):
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite {name}")
        if (source_K[..., 0, 0] <= 0).any() or (source_K[..., 1, 1] <= 0).any() \
                or (query_K[..., 0, 0] <= 0).any() or (query_K[..., 1, 1] <= 0).any():
            raise ValueError("camera focal lengths must be positive")
        if sources == 0:
            return torch.zeros_like(query_latent), query_latent.new_zeros(batch, queries, 1, height, width), {
                "coverage": query_latent.new_zeros(()), "depth_entropy": query_latent.new_zeros(())}
        query = self.encode(query_latent)
        query = self.query_projection(query.flatten(0, 1)).unflatten(0, (batch, queries))
        allowed = source_valid[:, None] & (source_ids[:, None] < cutoffs[:, :, None])
        relative = relative_cameras(source_cameras, query_cameras)
        baseline = relative[..., :3, 3].norm(dim=-1).masked_fill(~allowed, 0).amax(-1)
        scale = torch.where(baseline > 1e-6, baseline, torch.ones_like(baseline))
        age = torch.log1p((cutoffs[:, :, None] - source_ids[:, None]).clamp_min(0).float()) / math.log(129)
        multiplicity = duplicate_multiplicity(encoded, source_cameras, source_K, allowed, scale)
        features, evidence, masks, entropies = [], [], [], []
        for start in range(0, sources, self.source_chunk_size):
            end = min(sources, start + self.source_chunk_size)
            inputs = (encoded[:, start:end], query, relative[:, :, start:end],
                      source_K[:, start:end], query_K, scale, allowed[:, :, start:end],
                      age[:, :, start:end], sigma)
            if torch.is_grad_enabled() and self.activation_checkpointing:
                result = checkpoint(self._transport, *inputs, use_reentrant=False)
            else:
                result = self._transport(*inputs)
            for destination, value in zip((features, evidence, masks, entropies), result):
                destination.append(value)
        values = torch.cat(features, dim=2)
        scores = torch.cat(evidence, dim=2) - multiplicity.log()[..., None, None]
        mask = torch.cat(masks, dim=2)
        weights = masked_softmax(scores, mask, dim=2)
        fused = torch.einsum("bqmhw,bqmchw->bqchw", weights.to(values.dtype), values)
        recalled = F.pixel_shuffle(self.readout(fused.flatten(0, 1)), 2).unflatten(0, (batch, queries))
        coverage = mask.any(2).float().flatten(0, 1)[:, None]
        coverage = F.interpolate(coverage, scale_factor=2, mode="nearest").unflatten(0, (batch, queries))
        recalled = recalled * coverage.to(recalled.dtype)
        entropy = (weights * torch.cat(entropies, dim=2)).sum(2)
        return recalled, coverage, {"coverage": coverage.mean(), "depth_entropy": entropy.mean()}
