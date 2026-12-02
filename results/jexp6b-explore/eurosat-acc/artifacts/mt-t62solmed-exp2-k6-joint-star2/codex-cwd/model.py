"""Residual classifier for 32-by-32 EuroSAT RGB tiles."""

import torch
from torch import nn


def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.SiLU(inplace=True),
            conv_bn(out_channels, out_channels),
        )
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.branch(x) + self.skip(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48),
            nn.SiLU(inplace=True),
            conv_bn(48, 48),
            nn.SiLU(inplace=True),
        )
        widths = (64, 112, 176, 256)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.MaxPool2d(2),
                ResidualBlock(in_channels, out_channels),
                ResidualBlock(out_channels, out_channels),
            )
            for in_channels, out_channels in zip((48, *widths[:-1]), widths)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(sum(widths[1:]), 10),
        )

    def forward(self, x):
        x = self.stem(x)
        features = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index > 0:
                features.append(x.mean(dim=(2, 3)))
        return self.classifier(torch.cat(features, dim=1))
