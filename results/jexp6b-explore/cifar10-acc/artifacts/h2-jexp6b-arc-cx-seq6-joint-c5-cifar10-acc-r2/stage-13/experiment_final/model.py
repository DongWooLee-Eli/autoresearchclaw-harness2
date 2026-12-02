"""Compact convolutional classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        x = F.gelu(self.norm1(x))
        return F.gelu(x + self.norm2(self.refine(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.stages = nn.Sequential(
            ConvStage(24, 64),
            ConvStage(64, 128),
            ConvStage(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(0, 1).reshape(12, -1)
        mean = patches.mean(dim=1, keepdim=True)
        centered = patches - mean
        covariance = centered @ centered.T / centered.size(1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean).flatten())

    def forward(self, x):
        x = self.stages(F.gelu(self.whiten(x)))
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(x)