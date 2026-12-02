"""Residual CIFAR-10 classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 8
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        scale = 2 * self.expand(F.gelu(self.reduce(pooled))).sigmoid()
        return x * scale[:, :, None, None]

class ResidualBlock(nn.Module):
    def __init__(self, channels, channel_gate):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.25)
        self.gate = ChannelGate(channels) if channel_gate else nn.Identity()

    def forward(self, x):
        return x + self.gate(self.residual(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth, channel_gate=False):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels, channel_gate) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 54, 3, padding=1, bias=False)
        self.whitening.requires_grad_(False)
        self.stage1 = Stage(54, 128, depth=2)
        self.stage2 = Stage(128, 256, depth=3, channel_gate=True)
        self.stage3 = Stage(256, 448, depth=2, channel_gate=True)
        self.classifier = nn.Linear(256 + 2 * 448, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:512], kernel_size=3, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.whitening.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.stage1(F.gelu(self.whitening(x)))
        middle = self.stage2(x)
        final = self.stage3(middle)
        features = torch.cat(
            (middle.mean(dim=(2, 3)), final.mean(dim=(2, 3)), final.amax(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(features)