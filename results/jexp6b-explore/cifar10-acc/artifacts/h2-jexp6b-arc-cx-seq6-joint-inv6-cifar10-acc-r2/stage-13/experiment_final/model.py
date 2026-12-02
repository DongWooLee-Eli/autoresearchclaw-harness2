"""CIFAR-10 classifier with a whitening stem and multiscale readout."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.1)

    def forward(self, x):
        return F.gelu(x + self.residual(x))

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
        self.stem = nn.Conv2d(3, 24, 2)
        with torch.no_grad():
            self.stem.weight.copy_(filters)
            self.stem.bias.zero_()
        self.stem.weight.requires_grad_(False)
        self.local_features = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            ResidualBlock(48),
        )
        self.stage1 = Stage(48, 96, depth=1)
        self.stage2 = Stage(96, 192, depth=2)
        self.stage3 = Stage(192, 256, depth=2)

        self.spatial = nn.Conv2d(256, 64, 1, bias=False)
        self.classifier = nn.Sequential(
            nn.LayerNorm(192 + 256 + 64 * 4),
            nn.Dropout(0.10),
            nn.Linear(192 + 256 + 64 * 4, 10),
        )

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        x = self.local_features(F.gelu(self.stem(x)))
        x = self.stage1(x)
        middle = self.stage2(x)
        final = self.stage3(middle)
        coarse = self.spatial(F.avg_pool2d(final, 2)).flatten(1)
        global_final = 0.5 * (final.mean(dim=(2, 3)) + final.amax(dim=(2, 3)))
        features = torch.cat((middle.mean(dim=(2, 3)), global_final, coarse), dim=1)
        return self.classifier(features)