"""Residual convolutional classifier for CIFAR-100."""

import torch.nn as nn

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.pool(x)
        return self.activation(self.conv(x) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResidualStage(64, 96),
            ResidualStage(96, 192),
            ResidualStage(192, 384),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(384, 100)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))