"""Residual CIFAR-10 classifier with a trainable whitening-initialized stem."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)

    def forward(self, x):
        projected = self.projection(x)
        return F.gelu(projected + self.residual(projected))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        nn.init.zeros_(self.stem.bias)

        self.stage1 = Stage(24, 64)
        self.stage2 = Stage(64, 192)
        self.stage3 = Stage(192, 384)
        self.context = nn.Sequential(
            nn.Conv2d(384, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Conv2d(192, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Conv2d(192, 384, 1, bias=False),
            nn.BatchNorm2d(384),
        )
        nn.init.constant_(self.context[-1].weight, 0.1)
        self.head = nn.Linear(192 + 384 + 4 * 384, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Use normalized patches sampled only from the training split.
        patches = F.unfold(images[::4].contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance.cpu())
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, images):
        # Keep the stem output at 32×32 so the three stages end at 4×4.
        images = F.pad(images, (0, 1, 0, 1), mode="reflect")
        features = self.stage1(F.gelu(self.stem(images)))
        middle = self.stage2(features)
        deep = self.stage3(middle)
        refined = deep + self.context(deep)
        spatial = F.avg_pool2d(refined, 2).flatten(1)
        pooled = torch.cat(
            (middle.mean(dim=(2, 3)), deep.amax(dim=(2, 3)), spatial), dim=1
        )
        return self.head(pooled)