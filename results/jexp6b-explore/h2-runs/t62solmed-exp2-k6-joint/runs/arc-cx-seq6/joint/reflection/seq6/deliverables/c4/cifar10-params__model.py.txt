"""Compact convolutional classifier for CIFAR-10."""

import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, axial=False):
        super().__init__()
        if axial:
            self.depthwise = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, (1, 3), padding=(0, 1),
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, in_channels, (3, 1), padding=(1, 0),
                          groups=in_channels, bias=False),
            )
        else:
            self.depthwise = nn.Conv2d(
                in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
            )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.norm(self.pointwise(self.depthwise(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 2, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2, ceil_mode=True),
        )
        self.expand = SeparableConv(8, 10)
        self.refine = SeparableConv(10, 10, axial=True)
        self.features = nn.Sequential(
            nn.MaxPool2d(2),
            SeparableConv(10, 14),
            nn.SiLU(),
            SeparableConv(14, 18),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.activation = nn.SiLU()
        self.classifier = nn.Linear(18, 10)
        self.vertical = nn.Sequential(
            nn.Linear(18, 3, bias=False),
            nn.Linear(3, 10, bias=False),
        )

    def forward(self, x):
        x = self.activation(self.expand(self.stem(x)))
        x = self.activation(x + self.refine(x))
        top, bottom = self.features(x).flatten(2).unbind(dim=2)
        return self.classifier((top + bottom) * 0.5) + self.vertical(top - bottom)

    def fuse_for_inference(self):
        """Fold running statistics and affine weights into convolution weights and biases."""
        self.train(False)
        self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        for block in self.modules():
            if isinstance(block, SeparableConv):
                block.pointwise = fuse_conv_bn_eval(block.pointwise, block.norm)
                block.norm = nn.Identity()