"""Compact residual image classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        x = F.gelu(self.norm(x))
        return F.gelu(x + self.refine_norm(self.refine(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(Stage(24, 64), Stage(64, 128), Stage(128, 256))
        self.classifier = nn.Linear(256, 10, bias=False)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images.contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T / (values.clamp_min(0) + 0.02).sqrt().unsqueeze(1)
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        return self.classifier(x.amax(dim=(2, 3)))