"""A multistage residual CNN with a training-set whitening stem."""

import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.1)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.branch(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=True)
        with torch.no_grad():
            self.whiten.weight.copy_(filters)
            self.whiten.bias.zero_()
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            Stage(24, 128, 1),
            Stage(128, 256, 2),
            Stage(256, 512, 2),
        )
        self.classifier = nn.Linear(1024, 10)

    def forward(self, x):
        x = self.features(self.whiten(x))
        pooled = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled)