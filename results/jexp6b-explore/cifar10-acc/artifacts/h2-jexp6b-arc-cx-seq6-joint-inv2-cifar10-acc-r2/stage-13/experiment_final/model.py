"""Compact residual CNN with a fixed, training-set whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.gelu(self.norm1(self.pool(self.project(x))))
        return F.gelu(x + self.norm2(self.conv(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stages = nn.Sequential(Stage(24, 64), Stage(64, 128), Stage(128, 256))
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = self.stages(F.gelu(self.whiten(x)))
        return self.classifier(x.amax(dim=(2, 3)))