"""Compact CIFAR-10 classifier with a trainable whitening-initialized stem."""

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

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(out_channels)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, x):
        x = F.gelu(self.norm(self.pool(self.conv(x))))
        return self.blocks(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3, bias=False)
        self.features = nn.Sequential(
            ConvGroup(54, 96, depth=2),
            ConvGroup(96, 160, depth=2),
            ConvGroup(160, 320, depth=2),
        )
        self.classifier = nn.Linear(640, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024], kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.05).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (1, 1, 1, 1), mode="reflect")))
        x = self.features(x)
        pooled = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled)