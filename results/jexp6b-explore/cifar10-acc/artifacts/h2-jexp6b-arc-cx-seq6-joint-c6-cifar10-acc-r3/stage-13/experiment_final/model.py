"""Residual CIFAR-10 classifier with 3-by-3 patch whitening."""

import torch
from torch import nn
import torch.nn.functional as F

class MixedPool(nn.Module):
    def forward(self, x):
        return 0.75 * F.max_pool2d(x, 2) + 0.25 * F.avg_pool2d(x, 2)

def downsample(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        MixedPool(),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        ResidualBlock(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels, drop_probability=0.0):
        super().__init__()
        self.drop_probability = drop_probability
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        nn.init.constant_(self.norm2.weight, 0.2)

    def forward(self, x):
        residual = F.gelu(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        if self.training and self.drop_probability:
            keep = 1 - self.drop_probability
            mask = torch.rand((len(x), 1, 1, 1), device=x.device) < keep
            residual = residual * mask.to(residual.dtype) / keep
        return F.gelu(x + residual)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 27, 3, padding=1, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stage1 = nn.Sequential(
            downsample(54, 96), ResidualBlock(96, drop_probability=0.05)
        )
        self.stage2 = nn.Sequential(
            downsample(96, 192), ResidualBlock(192, drop_probability=0.10)
        )
        self.stage3 = nn.Sequential(downsample(192, 384), ResidualBlock(384))
        self.classifier = nn.Linear(5 * 384 + 192, 10)

    @torch.no_grad()
    def fit_whitening(self, training_images):
        # Estimate the covariance from overlapping training patches.
        patches = F.unfold(
            training_images[:1024].contiguous(), kernel_size=3, stride=2
        ).transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.02).rsqrt()[:, None]
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))

    def forward(self, x):
        x = self.whiten(x)
        x = self.stage1(F.gelu(torch.cat((x, -x), dim=1)))
        middle = self.stage2(x)
        x = self.stage3(middle)
        spatial_avg = F.avg_pool2d(x, 2).flatten(1)
        pooled = torch.cat(
            (spatial_avg, x.amax(dim=(2, 3)), middle.mean(dim=(2, 3))), dim=1
        )
        return self.classifier(pooled)