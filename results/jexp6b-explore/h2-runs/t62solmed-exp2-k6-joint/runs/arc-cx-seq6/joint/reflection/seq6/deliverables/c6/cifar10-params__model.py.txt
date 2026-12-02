"""Compact CIFAR-10 classifier with vertical spatial pooling."""

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                padding=kernel_size // 2, groups=groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def fold_batch_norm(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        self[1] = nn.Identity()

def separable(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        ConvNormAct(in_channels, out_channels, 1, groups=pointwise_groups),
    )

class MirrorStem(nn.Module):
    """Share the first feature extractor across horizontal reflections."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, 1, bias=False),
            ConvNormAct(6, 6, 3, groups=6),
            separable(6, 6),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        paired = torch.cat((x, x.flip(dims=(-1,))), dim=0)
        direct, reflected = self.features(paired).chunk(2, dim=0)
        return torch.cat((direct, reflected.flip(dims=(-1,))), dim=1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            MirrorStem(),
            separable(12, 16),
            nn.MaxPool2d(2),
        )
        self.refine = separable(16, 16, pointwise_groups=4)
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.vertical_weight = nn.Parameter(torch.zeros(16))
        self.classifier = nn.Linear(16, 10)

    def forward(self, x):
        features = self.net(x)
        bands = self.pool(features + self.refine(features)).squeeze(-1)
        top, bottom = bands.unbind(dim=-1)
        pooled = 0.5 * (top + bottom)
        contrast = 0.5 * (top - bottom)
        return self.classifier(pooled + self.vertical_weight * contrast)

    def fold_batch_norm(self):
        self.eval()
        for block in self.modules():
            if isinstance(block, ConvNormAct):
                block.fold_batch_norm()