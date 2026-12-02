"""Compact classifier with a factorized spatial readout."""

import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

class ChannelExpansion(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(16, 16, 1, groups=2, bias=False)
        self.norm = nn.BatchNorm2d(32)

    def forward(self, x):
        # Interleave carried and projected channels before grouped refinement.
        return self.norm(torch.stack((x, self.project(x)), dim=2).flatten(1, 2))

    @torch.no_grad()
    def fold_normalization(self):
        norm = self.norm
        if isinstance(norm, nn.BatchNorm2d):
            scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
            affine = nn.Conv2d(
                32, 32, 1, groups=32, device=scale.device, dtype=scale.dtype
            )
            affine.weight.copy_(scale.reshape(32, 1, 1, 1))
            affine.bias.copy_(norm.bias - norm.running_mean * scale)
            self.norm = affine.eval()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.Conv2d(8, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            ChannelExpansion(),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 1, groups=8, bias=False),
            nn.BatchNorm2d(32),
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Conv2d(32, 6, 1, bias=False),
            nn.Conv2d(6, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
        )
        self.spatial_weights = nn.Parameter(torch.full((12, 4), 0.25))
        self.classifier = nn.Linear(12, 10)

    def forward(self, x):
        x = self.features(x)
        regions = self.head(x + self.refine(x)).flatten(2)
        pooled = (regions * self.spatial_weights).sum(dim=2)
        return self.classifier(pooled)

    def prepare_for_inference(self):
        self.eval()
        for layer in self.features:
            if isinstance(layer, ChannelExpansion):
                layer.fold_normalization()
        for block in (self.features, self.refine, self.head):
            for index in range(1, len(block)):
                if isinstance(block[index], nn.BatchNorm2d):
                    block[index - 1] = fuse_conv_bn_eval(block[index - 1], block[index])
                    block[index] = nn.Identity()