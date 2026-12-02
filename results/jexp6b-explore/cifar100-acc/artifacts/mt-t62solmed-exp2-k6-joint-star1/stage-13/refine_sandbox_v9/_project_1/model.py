"""Multi-scale residual classifier for CIFAR-100."""

import torch
from torch import nn

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = conv_bn(channels, channels)
        self.conv2 = conv_bn(channels, channels)
        self.act = nn.GELU(approximate="tanh")
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x):
        return self.act(x + self.conv2(self.act(self.conv1(x))))

def stage(in_channels, out_channels):
    return nn.Sequential(
        nn.MaxPool2d(2),
        conv_bn(in_channels, out_channels),
        nn.GELU(approximate="tanh"),
        ResidualBlock(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48),
            nn.GELU(approximate="tanh"),
            conv_bn(48, 64),
            nn.GELU(approximate="tanh"),
        )
        self.stage1 = stage(64, 128)
        self.stage2 = stage(128, 256)
        self.stage3 = stage(256, 384)
        self.pool = nn.AdaptiveAvgPool2d(2)
        features = (256 + 384) * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.15),
            nn.Linear(features, 100),
        )

    def forward(self, x):
        fine = self.stage2(self.stage1(self.stem(x)))
        coarse = self.stage3(fine)
        features = torch.cat(
            (self.pool(fine).flatten(1), self.pool(coarse).flatten(1)), dim=1
        )
        return self.classifier(features)