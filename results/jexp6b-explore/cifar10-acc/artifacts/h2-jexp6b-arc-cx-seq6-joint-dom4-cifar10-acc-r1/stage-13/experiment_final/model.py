"""Residual CIFAR-10 classifier with a training-set patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, channel_attention):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)
        self.gate = None
        if channel_attention:
            self.gate = nn.Sequential(
                nn.Linear(channels, channels // 8),
                nn.GELU(),
                nn.Linear(channels // 8, channels),
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        residual = self.residual(x)
        if self.gate is not None:
            scale = 2 * self.gate(residual.mean(dim=(2, 3))).sigmoid()
            residual = residual * scale[:, :, None, None]
        return F.gelu(x + residual)

class Stage(nn.Sequential):
    def __init__(self, in_channels, channels, blocks, channel_attention=False):
        super().__init__(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            *(ResidualBlock(channels, channel_attention) for _ in range(blocks)),
        )

class CNN(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3, padding=1, bias=True)
        self.stage1 = Stage(54, 128, 2)
        self.stage2 = Stage(128, 192, 3, channel_attention=True)
        self.stage3 = Stage(192, 320, 2, channel_attention=True)
        self.head = nn.Linear(128 + 192 + 2 * 320, 10)
        self.init_whitening(train_images)

    @torch.no_grad()
    def init_whitening(self, images):
        patches = F.unfold(images[::4], kernel_size=3, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.shape[0]
        values, vectors = torch.linalg.eigh(covariance.cpu())
        filters = vectors.T.flip(0) * (values.flip(0).clamp_min(0) + 0.04).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean.cpu()))
        self.stem.weight.requires_grad_(False)

    def forward(self, x):
        early = self.stage1(F.gelu(self.stem(x)))
        middle = self.stage2(early)
        deep = self.stage3(middle)
        pooled = torch.cat(
            (
                early.mean(dim=(2, 3)),
                middle.mean(dim=(2, 3)),
                deep.amax(dim=(2, 3)),
                deep.mean(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.head(pooled)