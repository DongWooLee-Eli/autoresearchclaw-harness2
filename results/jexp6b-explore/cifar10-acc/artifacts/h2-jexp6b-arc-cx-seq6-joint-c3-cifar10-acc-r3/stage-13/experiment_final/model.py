"""A CIFAR classifier with a training-data patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, x):
        x = self.down(x)
        x = F.gelu(x + self.refine(x))
        return x + self.residual(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.features = nn.Sequential(
            ConvStage(24, 128),
            ConvStage(128, 256),
            ConvStage(256, 512),
        )
        self.head = nn.Linear(1024, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.features(F.gelu(self.whiten(x)))
        x = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        return self.head(x)