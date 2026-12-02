"""Residual CIFAR-10 classifier with a training-only whitening stem."""

import torch
import torch.nn.functional as F
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.projection_norm = nn.BatchNorm2d(out_channels, momentum=0.3)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.3)
        nn.init.constant_(self.refine_norm.weight, 0.5)

    def forward(self, x):
        x = F.max_pool2d(self.projection(x), 2, ceil_mode=True)
        x = self.projection_norm(x)
        residual = self.refine_norm(self.refine(F.gelu(x)))
        return F.gelu(x + residual)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 128),
        )
        self.classifier = nn.Linear(4 * 128, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = (
            images.unfold(2, 2, 4)
            .unfold(3, 2, 4)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(-1, 12)
        )
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        scales = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
        basis = eigenvectors.T * scales[:, None]
        filters = torch.cat((basis, -basis), dim=0).to(images.device)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, images):
        features = self.features(F.gelu(self.whiten(images)))
        averages = F.avg_pool2d(features, 2)
        peaks = F.max_pool2d(features, 2)
        pooled = 0.75 * averages + 0.25 * peaks
        return self.classifier(pooled.flatten(1))