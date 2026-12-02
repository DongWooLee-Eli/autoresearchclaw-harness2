"""Convolutional classifier for 32 by 32 RGB images."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.gelu(self.norm1(self.pool(self.down(x))))
        return F.gelu(self.norm2(self.conv(x)) + x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.stages = nn.Sequential(
            ConvStage(24, 64),
            ConvStage(64, 128),
            ConvStage(128, 256),
        )
        self.head = nn.Linear(256, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Estimate the covariance of 2 by 2 RGB patches using training images.
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches.sub_(patches.mean(dim=0))
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))
        self.stem.bias.zero_()

    def forward(self, x):
        x = self.stages(F.gelu(self.stem(x)))
        return self.head(x.amax(dim=(2, 3))) * 0.25