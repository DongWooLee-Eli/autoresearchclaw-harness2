"""Whitened residual CNN with a shared trunk and complementary pooling heads."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, drop_probability):
        super().__init__()
        self.drop_probability = drop_probability
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.2)

    def forward(self, features):
        residual = self.branch(F.gelu(features))
        if self.training and self.drop_probability > 0:
            keep = 1 - self.drop_probability
            mask = torch.rand(
                (features.size(0), 1, 1, 1), device=features.device
            ) < keep
            residual = residual * (mask.to(residual.dtype) / keep)
        return features + residual

class ConvStage(nn.Sequential):
    def __init__(self, in_channels, out_channels, drop_probabilities, pool=None):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2) if pool is None else pool,
            nn.BatchNorm2d(out_channels),
            *(ResidualBlock(out_channels, p) for p in drop_probabilities),
            nn.GELU(),
        )

class SpatialAttention(nn.Module):
    def __init__(self, channels, size=8, heads=4, head_dim=32):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        width = heads * head_dim
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * width, bias=False)
        self.project = nn.Linear(width, channels, bias=False)
        self.gain = nn.Parameter(torch.full((channels,), 0.1))

        axis = torch.arange(size)
        coordinates = torch.stack(torch.meshgrid(axis, axis, indexing="ij")).flatten(1)
        offsets = coordinates[:, :, None] - coordinates[:, None, :] + size - 1
        span = 2 * size - 1
        self.register_buffer(
            "relative_index", offsets[0] * span + offsets[1], persistent=False
        )
        self.relative_bias = nn.Parameter(torch.zeros(heads, span * span))

    def forward(self, features):
        batch, channels, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens)).reshape(
            batch, height * width, 3, self.heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        bias = self.relative_bias[:, self.relative_index].to(query.dtype)
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        context = context.transpose(1, 2).reshape(batch, height * width, -1)
        residual = self.project(context) * self.gain.to(context.dtype)
        return (tokens + residual).transpose(1, 2).reshape(batch, channels, height, width)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.early = ConvStage(24, 96, (0.0, 0.02))
        self.middle = ConvStage(96, 192, (0.03, 0.04))
        self.primary_stage = ConvStage(192, 448, (0.05, 0.06, 0.08))
        self.primary_head = nn.Linear(896, 10, bias=False)
        self.spatial_attention = SpatialAttention(192)
        self.secondary_stage = ConvStage(
            192, 320, (0.04, 0.07), pool=nn.AvgPool2d(2)
        )
        self.secondary_head = nn.Linear(640, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.contiguous(), kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        patches -= patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        scales = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
        filters = eigenvectors.T * scales[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)
        self.whiten.weight.copy_(filters)

    def forward(self, images, return_heads=False):
        features = self.middle(self.early(F.gelu(self.whiten(images))))
        features = self.spatial_attention(features)

        primary = self.primary_stage(features)
        primary_summary = torch.cat(
            (primary.mean(dim=(2, 3)), primary.amax(dim=(2, 3))), dim=1
        )
        primary_logits = self.primary_head(primary_summary).float()

        secondary = self.secondary_stage(features).float().flatten(2)
        # Log-mean-exp pooling distributes gradients across strong spatial responses.
        smooth_max = ((2 * secondary).logsumexp(dim=2) - math.log(secondary.size(2))) / 2
        secondary_summary = torch.cat((secondary.mean(dim=2), smooth_max), dim=1)
        secondary_logits = self.secondary_head(secondary_summary).float()

        combined = 0.65 * primary_logits + 0.35 * secondary_logits
        if return_heads:
            return combined, primary_logits, secondary_logits
        return combined