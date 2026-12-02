"""Residual CIFAR-10 classifier with a training-fitted whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels, pool_first=True):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2) if pool_first else nn.Identity(),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.pool = nn.Identity() if pool_first else nn.MaxPool2d(2)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)

    def forward(self, x):
        x = self.project(x)
        return self.pool(F.gelu(x + self.residual(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.stage1 = Stage(24, 96, pool_first=False)
        self.stage2 = Stage(96, 192)
        self.stage3 = Stage(192, 384)
        self.classifier = nn.Linear(192 + 384, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.05).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    @staticmethod
    def pool_features(features):
        return 0.5 * (features.mean(dim=(2, 3)) + features.amax(dim=(2, 3)))

    def forward(self, x):
        # Keep a 32-pixel grid through whitening and the first residual block.
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        fine = self.stage2(self.stage1(F.gelu(self.whiten(x))))
        coarse = self.stage3(fine)
        pooled = torch.cat((0.5 * self.pool_features(fine), self.pool_features(coarse)), dim=1)
        return self.classifier(pooled)