"""Compact CIFAR-10 classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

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
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 192),
        )
        self.classifier = nn.Linear(192, 10)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    @torch.no_grad()
    def fit_whitening(self, images):
        # Use one 2x2 patch per 4x4 tile of each training image.
        patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches.float().div_(255).sub_(0.5)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(x)