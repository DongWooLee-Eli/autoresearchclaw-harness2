"""Compact residual classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = conv_block(channels, channels)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.gelu(x + self.refine(self.conv(x)))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, blocks):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(blocks)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.early = Stage(24, 64, blocks=1)
        self.middle = Stage(64, 128, blocks=2)
        self.late = Stage(128, 320, blocks=2)
        self.classifier = nn.Linear(128 * 4 + 320, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))
        self.stem.bias.zero_()

    def forward(self, x):
        middle = self.middle(self.early(F.gelu(self.stem(x))))
        spatial = F.avg_pool2d(middle, 4).flatten(1)
        deep = self.late(middle).mean(dim=(2, 3))
        return self.classifier(torch.cat((spatial, deep), dim=1))