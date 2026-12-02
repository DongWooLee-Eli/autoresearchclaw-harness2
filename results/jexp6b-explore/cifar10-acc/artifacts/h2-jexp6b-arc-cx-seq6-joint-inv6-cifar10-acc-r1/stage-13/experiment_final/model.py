"""Compact CIFAR-10 classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.1)

    def forward(self, x):
        return x + self.residual(x)

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // 8),
            nn.GELU(),
            nn.Linear(channels // 8, channels),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        weight = 2 * self.gate(x.mean(dim=(2, 3))).sigmoid()
        return x * weight[:, :, None, None]

def residual_stage(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        ResidualBlock(out_channels),
        ResidualBlock(out_channels),
        ChannelGate(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        self.learned_stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(24),
        )
        self.stage1 = residual_stage(48, 96)
        self.stage2 = residual_stage(96, 192)
        self.stage3 = residual_stage(192, 384)
        self.classifier = nn.Linear(96 + 192 + 2 * 384, 10)

    @torch.no_grad()
    def init_whitening(self, images):
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        # Keep a 32x32 grid after the 2x2 stem for three even downsampling steps.
        whitened = self.stem(F.pad(x, (0, 1, 0, 1), mode="reflect"))
        learned = self.learned_stem(x)
        fine = self.stage1(F.gelu(torch.cat((whitened, learned), dim=1)))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        pooled = torch.cat(
            (
                fine.mean(dim=(2, 3)),
                middle.mean(dim=(2, 3)),
                coarse.mean(dim=(2, 3)),
                coarse.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(pooled)