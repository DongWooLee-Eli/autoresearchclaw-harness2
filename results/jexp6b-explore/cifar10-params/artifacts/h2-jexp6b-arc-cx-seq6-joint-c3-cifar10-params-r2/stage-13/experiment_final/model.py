"""A compact convolutional classifier with a shared regional readout."""

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, pointwise_groups=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.Conv2d(
                in_channels, out_channels, 1, groups=pointwise_groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.residual = in_channels == out_channels
        self.activation = nn.SiLU()

    def forward(self, x):
        y = self.layers(x)
        if self.residual:
            y = y + x
        return self.activation(y)

class RegionalReadout(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(channels, 10)
        self.vertical_weight = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        regions = self.pool(x).squeeze(-1).transpose(1, 2)
        top, bottom = self.classifier(regions).unbind(dim=1)
        return 0.5 * (top + bottom) + self.vertical_weight * (top - bottom)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            SeparableConv(8, 8),
            nn.MaxPool2d(2),
            SeparableConv(8, 12),
            SeparableConv(12, 12, pointwise_groups=2),
            nn.MaxPool2d(2),
            SeparableConv(12, 16),
            SeparableConv(16, 16, pointwise_groups=2),
            RegionalReadout(16),
        )
        # Apply the same depthwise filters on both sides of the second pool.
        self.net[8].layers[0] = self.net[6].layers[0]

    def forward(self, x):
        return self.net(x)

    def fold_batch_norms(self):
        """Convert the trained model in place for inference."""
        self.train(False)
        self.net[0] = fuse_conv_bn_eval(self.net[0], self.net[1])
        self.net[1] = nn.Identity()
        for block in self.net:
            if isinstance(block, SeparableConv):
                layers = block.layers
                layers[1] = fuse_conv_bn_eval(layers[1], layers[2])
                layers[2] = nn.Identity()