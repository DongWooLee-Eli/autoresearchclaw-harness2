"""Residual CIFAR classifier with a training-set patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels)
        self.conv2 = conv_bn(out_channels, out_channels)
        nn.init.constant_(self.conv2[-1].weight, 0.2)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return F.gelu(self.conv2(F.gelu(self.conv1(x))) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.GELU(),
            conv_bn(24, 64, kernel_size=1),
            nn.GELU(),
            nn.MaxPool2d(2, ceil_mode=True),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(64, 96),
            ResidualBlock(96, 96),
            nn.MaxPool2d(2),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(96, 160),
            ResidualBlock(160, 160),
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(160, 256),
            ResidualBlock(256, 256),
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(160 + 5 * 256),
            nn.Dropout(0.18),
            nn.Linear(160 + 5 * 256, 100),
        )

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance.cpu())
        filters = vectors.T / (values.clamp_min(0) + 0.008).sqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = self.stage1(self.stem(self.whiten(x)))
        mid = self.stage2(x)
        x = self.stage3(mid)
        pooled = torch.cat(
            (mid.mean(dim=(2, 3)), F.avg_pool2d(x, 2).flatten(1),
             x.amax(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(pooled)