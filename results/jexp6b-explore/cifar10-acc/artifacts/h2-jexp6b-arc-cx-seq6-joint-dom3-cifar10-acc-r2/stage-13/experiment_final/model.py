"""Compact residual classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, residual_depth, *, pool_after_residual=False):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.pool_after_residual = pool_after_residual

        layers = []
        for index in range(residual_depth):
            layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False))
            norm = nn.BatchNorm2d(out_channels)
            layers.append(norm)
            if index < residual_depth - 1:
                layers.append(nn.GELU(approximate="tanh"))
        # Give deeper branches a smaller initial contribution to the shortcut.
        if residual_depth > 1:
            nn.init.constant_(norm.weight, 0.25)
        self.residual = nn.Sequential(*layers)

    def forward(self, x):
        x = self.down(x)
        if not self.pool_after_residual:
            x = F.max_pool2d(x, 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        x = F.gelu(x + self.residual(x), approximate="tanh")
        if self.pool_after_residual:
            x = F.max_pool2d(x, 2)
        return x

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.blocks = nn.Sequential(
            ConvBlock(24, 96, residual_depth=2, pool_after_residual=True),
            ConvBlock(96, 192, residual_depth=2),
            ConvBlock(192, 384, residual_depth=2),
        )
        self.classifier = nn.Linear(384, 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        # Each patch is drawn from the training split and uses the same
        # channel and spatial ordering as the convolution kernel.
        patches = F.unfold(images.permute(0, 3, 1, 2), 2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.blocks(x)
        pooled = 0.5 * (x.amax(dim=(2, 3)) + x.mean(dim=(2, 3)))
        return self.classifier(pooled)