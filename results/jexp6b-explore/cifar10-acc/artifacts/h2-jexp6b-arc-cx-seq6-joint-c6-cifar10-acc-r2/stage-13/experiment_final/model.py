"""Compact residual classifier with a fixed, training-fitted input projection."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pool_first=False):
        super().__init__()
        self.pool_first = pool_first
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        if self.pool_first:
            x = F.max_pool2d(x, 2)
        x = F.gelu(self.norm1(x))
        x = F.gelu(x + self.norm2(self.conv2(x)))
        return x if self.pool_first else F.max_pool2d(x, 2)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.requires_grad_(False)
        self.blocks = nn.Sequential(
            ConvBlock(24, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256, pool_first=True),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        center = patches.mean(dim=0)
        patches = patches - center
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ center))

    def forward(self, x):
        x = self.blocks(F.gelu(self.whiten(x)))
        return self.classifier(x.amax(dim=(2, 3)))