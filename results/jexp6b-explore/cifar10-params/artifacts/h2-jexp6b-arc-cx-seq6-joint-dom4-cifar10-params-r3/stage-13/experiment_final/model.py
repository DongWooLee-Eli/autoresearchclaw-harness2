"""Compact convolutional classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                padding=kernel_size // 2, groups=groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def fuse_for_inference(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        self[1] = nn.Identity()

def conv_block(in_channels, out_channels, kernel_size, groups=1):
    return nn.Sequential(
        ConvNorm(in_channels, out_channels, kernel_size, groups),
        nn.SiLU(inplace=True),
    )

class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, mixing_groups=1):
        super().__init__()
        self.depthwise = conv_block(in_channels, in_channels, 3, groups=in_channels)
        self.pointwise = ConvNorm(in_channels, out_channels, 1, groups=mixing_groups)
        self.activate = nn.SiLU(inplace=True)
        self.residual = in_channels == out_channels

    def forward(self, x):
        features = self.pointwise(self.depthwise(x))
        if self.residual:
            features = features + x
        return self.activate(features)

class ChannelAffine(nn.Module):
    def __init__(self, norm):
        super().__init__()
        with torch.no_grad():
            scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
            bias = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("bias", bias.view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.bias

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, 1, bias=False),
            conv_block(12, 12, 3, groups=12),
            nn.MaxPool2d(2),
            SeparableBlock(12, 16),
        )
        self.spatial_filter = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False)
        self.spatial_norms = nn.ModuleList([nn.BatchNorm2d(16) for _ in range(3)])
        self.mixers = nn.ModuleList(
            ConvNorm(16, 16, 1, groups=groups) for groups in (2, 2, 4)
        )
        self.downsample = nn.Sequential(nn.MaxPool2d(2), nn.ChannelShuffle(2))
        self.shuffle = nn.ChannelShuffle(2)
        self.pool = nn.AvgPool2d(4)
        self.spatial_weights = nn.Parameter(torch.full((16, 2), 0.5))
        self.classifier = nn.Linear(16, 10)

    def refine(self, x, stage):
        features = self.spatial_filter(x)
        features = torch.nn.functional.silu(self.spatial_norms[stage](features))
        return torch.nn.functional.silu(x + self.mixers[stage](features))

    def forward(self, x):
        x = self.refine(self.stem(x), 0)
        x = self.refine(self.downsample(x), 1)
        x = self.refine(self.shuffle(x), 2)
        rows = self.pool(x).sum(dim=3)
        pooled = (rows * self.spatial_weights).sum(dim=2)
        return self.classifier(pooled)

    def fuse_for_inference(self):
        self.eval()
        for stage, norm in enumerate(self.spatial_norms):
            self.spatial_norms[stage] = ChannelAffine(norm)
        for block in self.modules():
            if isinstance(block, ConvNorm):
                block.fuse_for_inference()