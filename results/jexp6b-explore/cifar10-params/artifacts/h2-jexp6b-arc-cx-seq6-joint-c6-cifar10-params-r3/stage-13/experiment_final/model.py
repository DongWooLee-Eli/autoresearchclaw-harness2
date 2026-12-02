"""Compact CNN with a shared final filter bank."""

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class SharedSpatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)

    def forward(self, x):
        return self.conv(x.reshape(-1, 4, *x.shape[-2:])).reshape_as(x)

class ChannelAffine(nn.Module):
    def __init__(self, norm):
        super().__init__()
        scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        bias = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.reshape(1, -1, 1, 1))
        self.register_buffer("bias", bias.reshape(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.bias

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, (1, 3), padding=(0, 1), bias=False),
            nn.Sequential(
                nn.Conv2d(8, 8, (3, 1), padding=(1, 0), groups=8, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            ),
            nn.Conv2d(8, 8, (3, 1), padding=(1, 0), groups=4, bias=False),
            nn.Sequential(
                nn.Conv2d(8, 8, (1, 3), padding=(0, 1), groups=8, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            ),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 8, (3, 1), padding=(1, 0), groups=8, bias=False),
            nn.Conv2d(8, 8, (1, 3), padding=(0, 1), groups=8, bias=False),
            conv_block(8, 12),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=False),
            conv_block(12, 12, groups=2),
            nn.AvgPool2d(2),
            SharedSpatial(),
        )
        self.final_norm = nn.BatchNorm2d(12)
        self.activation = nn.SiLU()
        self.classifier = nn.Linear(12, 10)

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for block in self.features:
            if isinstance(block, nn.Sequential) and isinstance(block[1], nn.BatchNorm2d):
                block[0] = fuse_conv_bn_eval(block[0], block[1])
                block[1] = nn.Identity()
        if isinstance(self.final_norm, nn.BatchNorm2d):
            self.final_norm = ChannelAffine(self.final_norm)

    def forward(self, x):
        x = self.features(x.mul(4.0).sub(2.0))
        x = self.activation(self.final_norm(x))
        return self.classifier(x.mean(dim=(-2, -1)))