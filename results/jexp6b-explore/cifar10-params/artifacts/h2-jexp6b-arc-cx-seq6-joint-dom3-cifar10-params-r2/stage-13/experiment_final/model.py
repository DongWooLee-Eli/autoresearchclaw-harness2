"""Compact CIFAR-10 classifier with a spatially pooled readout."""

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class DepthwiseBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, groups=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.mix(x + self.spatial(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 12, (3, 1), padding=(1, 0), groups=4, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 12, (1, 3), padding=(0, 1), groups=12, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.ChannelShuffle(4),
            nn.Conv2d(12, 12, 1, groups=3, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(3),
            DepthwiseBlock(12, 12),
            nn.AdaptiveAvgPool2d((2, 2)),
        )

        self.spatial_weights = nn.Parameter(torch.full((12, 2), 0.5))
        self.classifier = nn.Linear(12, 10)

    def forward(self, x):
        pooled = self.features(x).mean(dim=-1)
        return self.classifier((pooled * self.spatial_weights).sum(dim=-1))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for block in self.features.modules():
            if isinstance(block, nn.Sequential):
                for index in range(len(block) - 1):
                    conv, norm = block[index], block[index + 1]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        block[index] = fuse_conv_bn_eval(conv, norm)
                        block[index + 1] = nn.Identity()