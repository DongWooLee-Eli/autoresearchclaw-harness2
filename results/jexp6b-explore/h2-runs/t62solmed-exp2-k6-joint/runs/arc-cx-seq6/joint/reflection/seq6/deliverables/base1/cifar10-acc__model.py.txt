"""Compact convolutional classifier for 32 x 32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, channels, extra_conv=False):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        layers = [
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        ]
        if extra_conv:
            layers.extend([
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            ])
        self.refine = nn.Sequential(*layers)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return x + self.branch(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            ConvStage(24, 64),
            ConvStage(64, 160, extra_conv=True),
            ResidualBlock(160),
            ConvStage(160, 320, extra_conv=True),
        )
        self.classifier = nn.Linear(640, 10)

    @torch.no_grad()
    def init_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = F.gelu(self.whiten(F.pad(x, (0, 1, 0, 1), mode="reflect")))
        x = self.features(x)
        pooled = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.classifier(pooled)