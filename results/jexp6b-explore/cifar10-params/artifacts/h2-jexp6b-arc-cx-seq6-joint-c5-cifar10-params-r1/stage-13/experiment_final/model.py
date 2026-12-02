"""Compact convolutional classifier for CIFAR-10."""
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SharedVertical(nn.Module):
    """Reuse each vertical kernel across four adjacent channels."""

    def __init__(self, channels):
        super().__init__()
        groups = channels // 4
        self.conv = nn.Conv2d(
            groups, groups, (3, 1), padding=(1, 0), groups=groups, bias=False
        )

    def forward(self, x):
        batch, channels, height, width = x.shape
        groups = channels // 4
        folded = x.reshape(batch, groups, 4, height, width).transpose(1, 2)
        filtered = self.conv(folded.reshape(batch * 4, groups, height, width))
        return filtered.reshape(batch, 4, groups, height, width).transpose(1, 2).reshape_as(x)

def axial_depthwise(channels):
    return nn.Sequential(
        SharedVertical(channels),
        nn.Conv2d(channels, channels, (1, 3), padding=(0, 1),
                  groups=channels, bias=False),
    )

def separable_conv(in_channels, out_channels, axial=False):
    return nn.Sequential(
        axial_depthwise(in_channels) if axial else nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        ),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False),
            nn.BatchNorm2d(6),
            nn.SiLU(),
            nn.Conv2d(6, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable_conv(8, 12),
            nn.MaxPool2d(2),
            separable_conv(12, 16, axial=True),
            nn.MaxPool2d(2),
        )
        self.final_block = nn.Sequential(
            axial_depthwise(16),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(16, 10)
        self.vertical_weight = nn.Parameter(torch.zeros(16))

    def forward(self, x):
        x = self.net(x)
        x = x + self.final_block(x)
        top, bottom = self.pool(x).squeeze(-1).unbind(dim=2)
        features = 0.5 * (top + bottom) + self.vertical_weight * (top - bottom)
        return self.classifier(features)

    def fuse_for_inference(self):
        self.eval()
        for conv_index in (0, 3):
            bn_index = conv_index + 1
            self.net[conv_index] = fuse_conv_bn_eval(self.net[conv_index], self.net[bn_index])
            self.net[bn_index] = nn.Identity()
        for block in (self.net[7], self.net[9]):
            block[1] = fuse_conv_bn_eval(block[1], block[2])
            block[2] = nn.Identity()
        self.final_block[0][1] = fuse_conv_bn_eval(self.final_block[0][1], self.final_block[1])
        self.final_block[1] = nn.Identity()