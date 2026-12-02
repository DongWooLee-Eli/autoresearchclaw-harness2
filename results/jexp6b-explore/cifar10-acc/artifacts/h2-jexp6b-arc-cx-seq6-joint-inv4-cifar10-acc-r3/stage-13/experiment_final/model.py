"""Residual convolutional classifier for 32-by-32 RGB images."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class WhiteningStem(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 24, 2, padding=1)
        self.weight.requires_grad_(False)
        nn.init.zeros_(self.bias)

    @torch.no_grad()
    def fit(self, images):
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.05).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.weight.copy_(torch.cat((filters, -filters), dim=0))

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.down(x)
        return self.activation(x + self.residual(x))

class Refinement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            conv_bn(channels, channels),
            nn.GELU(),
            conv_bn(channels, channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.1)

    def forward(self, x):
        return x + self.residual(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = WhiteningStem()
        self.stage1 = Stage(24, 64)
        self.stage2 = nn.Sequential(Stage(64, 128), Refinement(128))
        self.stage3 = nn.Sequential(Stage(128, 256), Refinement(256))
        self.head = nn.Linear(64 + 128 + 4 * 256, 10)

    def forward(self, x):
        fine = self.stage1(F.gelu(self.stem(x)))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        features = torch.cat(
            (
                fine.mean(dim=(2, 3)),
                middle.mean(dim=(2, 3)),
                F.avg_pool2d(coarse, 2).flatten(1),
            ),
            dim=1,
        )
        return self.head(features)