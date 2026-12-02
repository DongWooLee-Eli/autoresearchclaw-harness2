"""Compact CIFAR-10 classifier with a spatially pooled head."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

def depthwise_conv(channels):
    return nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

def pointwise_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_block(3, 12)
        self.shared_spatial = depthwise_conv(12)
        self.local = pointwise_block(12, 12)
        self.middle = pointwise_block(12, 12)
        self.final_spatial = depthwise_conv(12)
        self.final = pointwise_block(12, 16)
        self.downsample = nn.MaxPool2d(2)
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.vertical_weight = nn.Parameter(torch.zeros(16))
        self.head = nn.Linear(16, 10)

    def fuse_for_inference(self):
        self.eval()
        for block in (self.stem, self.local, self.middle, self.final):
            conv, norm = block[-3], block[-2]
            block[-3] = fuse_conv_bn_eval(conv, norm)
            block[-2] = nn.Identity()

    def forward(self, x):
        x = self.downsample(self.stem(x * 4.0 - 2.0))
        x = self.downsample(x + self.local(self.shared_spatial(x)))
        x = x + self.middle(self.shared_spatial(x))
        x = x + self.middle(self.shared_spatial(x))
        x = self.final(self.final_spatial(x))
        bands = self.pool(x).squeeze(-1)
        top, bottom = bands.unbind(dim=-1)
        pooled = 0.5 * (top + bottom) + self.vertical_weight * (top - bottom)
        return self.head(pooled)