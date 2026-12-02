"""Convolutional classifier for 32 by 32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, residual_scale=1.0):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.refine[-1].weight, residual_scale)

    def forward(self, x):
        return F.gelu(x + self.refine(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            ResidualBlock(out_channels),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 54, 3, padding=1, bias=False)
        self.whitening.requires_grad_(False)
        self.features = nn.Sequential(
            nn.BatchNorm2d(54),
            nn.GELU(),
            nn.Conv2d(54, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            Stage(64, 80),
            Stage(80, 160),
            ResidualBlock(160, residual_scale=0.2),
            Stage(160, 320),
            ResidualBlock(320, residual_scale=0.2),
        )
        self.classifier = nn.Linear(640, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Fit the regularized patch basis on the first training minibatch.
        patches = F.unfold(images.float(), kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        centered = patches - patches.mean(dim=0)
        covariance = centered.T @ centered / (centered.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt().unsqueeze(1)
        filters = filters.reshape(27, 3, 3, 3)
        # Paired signs retain both polarities through the first activation.
        self.whitening.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = self.features(self.whitening(x))
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled)