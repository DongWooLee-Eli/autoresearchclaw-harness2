"""Compact residual classifier for 32-by-32 RGB images."""

import torch.nn as nn

def conv_bn(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels, stride)
        self.conv2 = conv_bn(out_channels, out_channels)
        self.activation = nn.SiLU(inplace=True)
        shortcut = []
        if stride != 1:
            shortcut.append(nn.AvgPool2d(stride, stride=stride, ceil_mode=True))
        if stride != 1 or in_channels != out_channels:
            shortcut.extend((
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            ))
        self.shortcut = nn.Sequential(*shortcut)

    def forward(self, x):
        features = self.conv2(self.activation(self.conv1(x)))
        return self.activation(features + self.shortcut(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 64),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(256, 10)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))