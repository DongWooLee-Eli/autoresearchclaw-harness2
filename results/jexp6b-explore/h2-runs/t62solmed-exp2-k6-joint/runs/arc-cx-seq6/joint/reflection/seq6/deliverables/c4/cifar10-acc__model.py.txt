"""Residual CNN with a full-resolution stem and stochastic depth."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.drop_probability = 0.0
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.1)

    def forward(self, x):
        residual = self.branch(x)
        if self.training and self.drop_probability > 0.0:
            survival = 1.0 - self.drop_probability
            keep = torch.rand((x.shape[0], 1, 1, 1), device=x.device) < survival
            residual = residual * keep / survival
        return x + residual

class Stage(nn.Sequential):
    def __init__(self, in_channels, channels, blocks):
        super().__init__(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            *(ResidualBlock(channels) for _ in range(blocks)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2, bias=False)
        self.whitening.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.Conv2d(24, 80, 3, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            ResidualBlock(80),
            ResidualBlock(80),
        )
        self.features = nn.Sequential(
            Stage(80, 144, 2),
            Stage(144, 288, 3),
            Stage(288, 576, 4),
        )
        self.classifier = nn.Linear(576, 10)

        blocks = [module for module in self.modules() if isinstance(module, ResidualBlock)]
        for depth, block in enumerate(blocks):
            block.drop_probability = 0.12 * depth / (len(blocks) - 1)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.05).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whitening.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        x = F.gelu(self.whitening(x))
        x = F.gelu(self.features(self.stem(x)))
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(x)