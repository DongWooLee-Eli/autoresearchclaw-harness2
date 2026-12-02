"""Residual CIFAR-10 classifier with a training-data whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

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
        nn.init.constant_(self.branch[-1].weight, 0.3)

    def forward(self, x):
        return F.gelu(x + self.branch(x))

class ConvGroup(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=0)
        self.stem.weight.requires_grad_(False)
        nn.init.zeros_(self.stem.bias)
        self.features = nn.Sequential(
            ConvGroup(24, 96, depth=2),
            ConvGroup(96, 224, depth=2),
            ConvGroup(224, 448, depth=3),
        )
        self.classifier = nn.Linear(2 * 448, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:512], kernel_size=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / (len(patches) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        x = F.gelu(self.stem(x))
        x = self.features(x)
        pooled = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled)