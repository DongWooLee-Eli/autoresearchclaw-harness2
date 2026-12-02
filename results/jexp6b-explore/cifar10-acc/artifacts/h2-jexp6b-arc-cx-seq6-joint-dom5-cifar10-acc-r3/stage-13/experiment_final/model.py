"""Residual convolutional classifier for 32-by-32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(features + self.residual(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(24, 96),
            ConvBlock(96, 192),
            ConvBlock(192, 384),
        )
        self.classifier = nn.Linear(768, 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))
        self.stem.bias.zero_()

    def forward(self, images):
        features = self.features(F.gelu(self.stem(images)))
        pooled = torch.cat((features.amax((2, 3)), features.mean((2, 3))), dim=1)
        return self.classifier(pooled)