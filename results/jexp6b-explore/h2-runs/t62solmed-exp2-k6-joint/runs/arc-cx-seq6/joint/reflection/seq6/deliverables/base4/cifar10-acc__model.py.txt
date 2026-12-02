"""Residual CIFAR-10 classifier with a data-initialized input layer."""

import torch
import torch.nn.functional as F
from torch import nn

class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.2)

    def forward(self, x):
        return F.gelu(x + self.branch(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(Residual(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=True)
        self.features = nn.Sequential(
            nn.GELU(),
            Stage(24, 96, depth=1),
            Stage(96, 192, depth=2),
            Stage(192, 384, depth=2),
        )
        self.classifier = nn.Linear(384, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(self.whiten(x))
        pooled = x.amax(dim=(2, 3)) + 0.5 * x.mean(dim=(2, 3))
        return 0.25 * self.classifier(pooled)