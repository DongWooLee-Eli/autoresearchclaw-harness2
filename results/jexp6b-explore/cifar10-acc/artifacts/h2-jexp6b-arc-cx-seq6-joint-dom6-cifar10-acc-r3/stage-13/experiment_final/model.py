"""Residual CIFAR-10 classifier with a training-set patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.conv1 = ConvNorm(out_channels, out_channels)
        self.conv2 = ConvNorm(out_channels, out_channels)
        nn.init.constant_(self.conv2[-1].weight, 0.1)

    def forward(self, x):
        x = F.gelu(self.norm(F.max_pool2d(self.down(x), 2)))
        return x + self.conv2(F.gelu(self.conv1(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(Stage(24, 64), Stage(64, 128), Stage(128, 256))
        self.head = nn.Linear(256, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Sample non-overlapping patches to estimate the 12-dimensional covariance.
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.03).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(F.gelu(self.whiten(x)))
        return self.head(x.amax(dim=(2, 3)))