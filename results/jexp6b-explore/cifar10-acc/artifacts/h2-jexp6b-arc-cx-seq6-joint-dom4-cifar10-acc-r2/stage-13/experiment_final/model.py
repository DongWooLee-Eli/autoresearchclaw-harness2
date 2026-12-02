"""Residual CIFAR-10 classifier with a fixed patch-whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, x):
        x = self.down(x)
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1, bias=True)
        self.stem.requires_grad_(False)
        self.features = nn.Sequential(
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_stem(self, images):
        # Use disjoint 2x2 patches from the training split.
        patches = F.unfold(images.contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters)).to(mean.device)
        self.stem.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        return self.classifier(x.amax(dim=(2, 3)))