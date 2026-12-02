"""Compact residual classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.gelu(self.norm1(F.max_pool2d(self.down(x), 2)))
        return F.gelu(x + self.norm2(self.conv(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.features = nn.Sequential(Stage(24, 64), Stage(64, 128), Stage(128, 256))
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images.contiguous().float(), kernel_size=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        x = self.features(x)
        return self.classifier(x.amax(dim=(2, 3)))