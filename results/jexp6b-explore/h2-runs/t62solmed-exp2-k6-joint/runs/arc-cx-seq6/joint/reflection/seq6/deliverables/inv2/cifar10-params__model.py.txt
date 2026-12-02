"""CIFAR-10 classifier with grouped mixing and a shared spatial head."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, groups):
        spatial = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, (3, 1), padding=(1, 0),
                groups=in_channels, bias=False,
            ),
            nn.Conv2d(
                in_channels, in_channels, (1, 3), padding=(0, 1),
                groups=in_channels, bias=False,
            ),
        )
        super().__init__(
            spatial,
            nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.append(nn.ChannelShuffle(groups))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 3, 1, bias=False),
            nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False),
            nn.Conv2d(6, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.features = nn.Sequential(
            SeparableConv(12, 16, groups=2),
            nn.MaxPool2d(2),
            SeparableConv(16, 24, groups=2),
        )
        self.refine = SeparableConv(24, 24, groups=4)
        self.downsample = nn.MaxPool2d(2)
        self.final_features = SeparableConv(24, 24, groups=4)
        self.final_features[0] = self.refine[0]
        self.head = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(24, 10, 1, bias=False),
        )
        self.spatial_weights = nn.Parameter(torch.full((10, 2, 2), 0.25))
        self.class_bias = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        x = self.features(self.stem(x))
        x = self.downsample(x + self.refine(x))
        class_scores = self.head(x + self.final_features(x))
        return (class_scores * self.spatial_weights).sum(dim=(2, 3)) + self.class_bias

    def fuse_for_inference(self):
        self.eval()
        for block, conv_index in (
            (self.stem, 2),
            (self.features[0], 1),
            (self.features[2], 1),
            (self.refine, 1),
            (self.final_features, 1),
        ):
            block[conv_index] = fuse_conv_bn_eval(block[conv_index], block[conv_index + 1])
            block[conv_index + 1] = nn.Identity()