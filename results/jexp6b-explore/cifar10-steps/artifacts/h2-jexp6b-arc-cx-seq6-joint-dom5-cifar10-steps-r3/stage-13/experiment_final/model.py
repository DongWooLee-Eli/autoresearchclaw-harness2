"""Residual CIFAR-10 CNN with patch whitening."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(self.refine(x) + x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 96, 5, padding=1)
        self.stem.requires_grad_(False)
        self.features = nn.Sequential(
            ConvGroup(96, 80),
            ConvGroup(80, 144),
            ConvGroup(144, 224),
        )
        self.classifier = nn.Linear(224, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = images.unfold(2, 5, 3).unfold(3, 5, 3)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 75)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = (patches.T @ patches) / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        # Keep the 48 highest-variance directions and regularize whitening.
        scales = (eigenvalues[-48:].clamp_min(0) + 0.01).rsqrt()
        filters = eigenvectors[:, -48:].T * scales[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = F.gelu(self.stem(x))
        x = self.features(x).amax(dim=(2, 3))
        return self.classifier(x) * 0.2