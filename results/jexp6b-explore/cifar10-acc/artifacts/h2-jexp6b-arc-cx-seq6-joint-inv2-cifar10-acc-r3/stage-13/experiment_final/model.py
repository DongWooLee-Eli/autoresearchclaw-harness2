"""Compact convolutional classifier for CIFAR-10."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return x + self.branch(x)

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels, blocks=1):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(blocks)))

    def forward(self, x):
        return F.gelu(self.blocks(self.downsample(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            ResidualBlock(48),
            nn.GELU(),
        )
        self.stage1 = ResidualStage(24 + 48, 160, blocks=2)
        self.stage2 = ResidualStage(160, 320, blocks=2)
        self.stage3 = ResidualStage(320, 640, blocks=2)
        self.classifier = nn.Linear(4 * 320 + 2 * 640, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.02).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        whitened = F.gelu(self.whiten(x))
        x = self.stage1(torch.cat((whitened, self.stem(whitened)), dim=1))
        middle = self.stage2(x)
        x = self.stage3(middle)
        spatial = F.avg_pool2d(middle, kernel_size=4).flatten(1)
        pooled = torch.cat((spatial, x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled)