"""Multi-scale residual classifier for CIFAR-100."""

import torch
from torch import nn

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, channels // 4, 1)
        self.expand = nn.Conv2d(channels // 4, channels, 1)
        self.act = nn.GELU(approximate="tanh")
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        summary = x.mean(dim=(2, 3), keepdim=True)
        scale = self.expand(self.act(self.reduce(summary))).sigmoid()
        return x * (2 * scale)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = conv_bn(channels, channels)
        self.conv2 = conv_bn(channels, channels)
        self.act = nn.GELU(approximate="tanh")
        self.gate = ChannelGate(channels)
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x):
        residual = self.conv2(self.act(self.conv1(x)))
        return self.act(x + self.gate(residual))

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
            ResidualBlock(64),
        )
        self.stage1 = stage(64, 128)
        self.stage2 = stage(128, 256)
        self.stage3 = stage(256, 384)
        self.pool = nn.AdaptiveAvgPool2d(2)
        features = 128 + (256 + 384) * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.15),
            nn.Linear(features, 100),
        )

    def forward(self, x):
        early = self.stage1(self.stem(x))
        fine = self.stage2(early)
        coarse = self.stage3(fine)
        features = torch.cat(
            (early.mean(dim=(2, 3)), self.pool(fine).flatten(1), self.pool(coarse).flatten(1)),
            dim=1,
        )
        return self.classifier(features)