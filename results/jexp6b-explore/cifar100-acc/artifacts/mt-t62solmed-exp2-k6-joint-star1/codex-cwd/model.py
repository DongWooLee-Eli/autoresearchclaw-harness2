"""Multi-scale residual classifier for CIFAR-100."""

import torch
from torch import nn


def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False
        ),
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


class DownsampleStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.max_pool = nn.MaxPool2d(2)
        self.avg_pool = nn.AvgPool2d(2)
        self.main = conv_bn(in_channels, out_channels)
        self.shortcut = conv_bn(in_channels, out_channels, kernel_size=1)
        self.act = nn.GELU(approximate="tanh")
        self.refine = ResidualBlock(out_channels)

    def forward(self, x):
        main = self.main(self.max_pool(x))
        shortcut = self.shortcut(self.avg_pool(x))
        return self.refine(self.act((main + shortcut) * (2 ** -0.5)))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 64),
            nn.GELU(approximate="tanh"),
            conv_bn(64, 96),
            nn.GELU(approximate="tanh"),
        )
        self.stage1 = DownsampleStage(96, 192)
        self.stage2 = DownsampleStage(192, 320)
        self.stage3 = DownsampleStage(320, 448)
        self.pool = nn.AdaptiveAvgPool2d(2)
        features = (320 + 448) * 4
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
