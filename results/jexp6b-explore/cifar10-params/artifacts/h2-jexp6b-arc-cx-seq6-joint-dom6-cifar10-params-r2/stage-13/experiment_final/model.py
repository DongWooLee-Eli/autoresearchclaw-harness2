"""CIFAR-10 classifier with convolution weights shared across stages."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ChannelAffine(nn.Module):
    """The inference coefficients of a batch normalization layer."""

    def __init__(self, norm):
        super().__init__()
        scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        shift = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("shift", shift.view(1, -1, 1, 1))

    def forward(self, x):
        return torch.addcmul(self.shift, x, self.scale)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        width = 24
        stages = 4
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.depthwise = nn.Conv2d(
            width, width, 3, padding=1, groups=width, bias=False,
        )
        self.mix = nn.Conv2d(width, width, 1, bias=False)
        self.spatial_norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in range(stages))
        self.channel_norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in range(stages))
        self.act = nn.SiLU()
        self.pool = nn.MaxPool2d(2)
        self.grid = nn.AdaptiveAvgPool2d((2, 2))
        self.project = nn.Conv2d(width, 10, 1, bias=False)
        self.spatial = nn.Parameter(torch.full((10, 4), 0.25))
        self.bias = nn.Parameter(torch.zeros(10))

    @torch.no_grad()
    def fold_for_inference(self):
        self.eval()
        self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        self.spatial_norms = nn.ModuleList(ChannelAffine(norm) for norm in self.spatial_norms)
        self.channel_norms = nn.ModuleList(ChannelAffine(norm) for norm in self.channel_norms)
        return self

    def forward(self, x):
        x = self.stem(x)
        for stage, (spatial_norm, channel_norm) in enumerate(
            zip(self.spatial_norms, self.channel_norms)
        ):
            if stage == 2:
                x = self.pool(x)
            residual = self.act(spatial_norm(self.depthwise(x)))
            x = self.act(x + channel_norm(self.mix(residual)))
        maps = self.project(self.grid(self.pool(x))).flatten(2)
        return (maps * self.spatial).sum(dim=2) + self.bias