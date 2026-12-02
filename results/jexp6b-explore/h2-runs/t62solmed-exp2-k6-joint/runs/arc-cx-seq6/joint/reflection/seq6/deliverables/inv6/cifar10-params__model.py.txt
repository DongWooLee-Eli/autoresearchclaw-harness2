"""Compact convolutional classifier for CIFAR-10."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, kernel_size=3, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, groups=groups, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 8),
            nn.MaxPool2d(2),
            conv_block(8, 12, groups=4),
            conv_block(12, 12, kernel_size=1),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=False),
            conv_block(12, 12, kernel_size=1, groups=2),
            nn.ChannelShuffle(2),
        )
        self.refine = nn.Sequential(
            conv_block(12, 12, groups=12),
            nn.Conv2d(12, 12, 1, groups=2, bias=False),
            nn.BatchNorm2d(12),
        )
        self.classifier = nn.Sequential(
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.readout = nn.Linear(12 + 6, 10)

    def forward(self, x):
        x = self.features(x)
        bands = self.classifier(x + self.refine(x)).squeeze(-1)
        top, bottom = bands.unbind(dim=-1)
        mean = (top + bottom) * 0.5
        contrast = (top[:, :6] - bottom[:, :6]) * 0.5
        return self.readout(torch.cat((mean, contrast), dim=1))

    def fold_batch_norm(self):
        """Replace each inference convolution and normalization pair with one convolution."""
        self.train(False)
        for block in tuple(self.modules()):
            if not isinstance(block, nn.Sequential):
                continue
            for index in range(len(block) - 1):
                conv, norm = block[index], block[index + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    block[index] = fuse_conv_bn_eval(conv, norm)
                    block[index + 1] = nn.Identity()