"""Compact CIFAR-10 classifier with a fixed patch-whitening stem."""
import torch
from torch import nn

class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding="same")
        self.stem.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            ConvBlock(24, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 10, bias=False),
        )

    @torch.no_grad()
    def initialize_stem(self, images):
        total = images.new_zeros(12, dtype=torch.float32)
        products = images.new_zeros((12, 12), dtype=torch.float32)
        count = 0
        for chunk in images.split(256):
            patches = chunk.float().unfold(2, 2, 2).unfold(3, 2, 2)
            patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
            total += patches.sum(dim=0)
            products += patches.T @ patches
            count += patches.size(0)
        mean = total / count
        covariance = products / count - mean.outer(mean)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        return self.features(self.stem(x)) * 0.2