"""Multi-scale residual classifier for CIFAR-100."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = conv_bn(channels, channels)
        self.conv2 = conv_bn(channels, channels)
        self.act = nn.GELU(approximate="tanh")
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x):
        return self.act(x + self.conv2(self.act(self.conv1(x))))

def stage(in_channels, out_channels, blocks):
    return nn.Sequential(
        nn.MaxPool2d(2),
        conv_bn(in_channels, out_channels),
        nn.GELU(approximate="tanh"),
        *(ResidualBlock(out_channels) for _ in range(blocks)),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.GELU(approximate="tanh"),
            conv_bn(24, 64),
            nn.GELU(approximate="tanh"),
            conv_bn(64, 64),
            nn.GELU(approximate="tanh"),
        )
        self.stage1 = stage(64, 128, 1)
        self.stage2 = stage(128, 256, 2)
        self.stage3 = stage(256, 384, 2)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.classifier = nn.Sequential(
            nn.LayerNorm((256 + 384) * 4),
            nn.Dropout(0.15),
            nn.Linear((256 + 384) * 4, 100),
        )

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Use nonoverlapping patches from the normalized training images.
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.03).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = self.whiten(F.pad(x, (0, 1, 0, 1), mode="reflect"))
        fine = self.stage2(self.stage1(self.stem(x)))
        coarse = self.stage3(fine)
        features = torch.cat(
            (self.pool(fine).flatten(1), self.pool(coarse).flatten(1)), dim=1
        )
        return self.classifier(features)