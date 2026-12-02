"""CIFAR-10 classifier with a training-set patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(channels, momentum=0.30),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels, momentum=0.30),
        )

    def forward(self, x):
        base = self.downsample(x)
        detail = self.refine(F.gelu(base))
        # Carry the first convolution's response directly into the block output.
        return F.gelu(0.5 * base + 0.8660254 * detail)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.blocks = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 160),
        )
        self.head = nn.Linear(160 * 4, 10, bias=False)
        self.shallow_head = nn.Linear(48 * 16 + 96 * 4, 10, bias=False)
        nn.init.zeros_(self.shallow_head.weight)

    @torch.no_grad()
    def initialize_stem(self, train_images):
        patches = F.unfold(train_images, kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.025).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        fine = self.blocks[0](F.gelu(self.stem(x)))
        middle = self.blocks[1](fine)
        coarse = self.blocks[2](middle)
        # Early features retain local color and texture on a finer grid.
        fine_features = F.avg_pool2d(fine, 4).flatten(1) * 0.5
        middle_features = F.avg_pool2d(middle, 4).flatten(1) * 0.5
        shallow = torch.cat((fine_features, middle_features), dim=1)
        deep_logits = self.head(F.avg_pool2d(coarse, 2).flatten(1))
        return deep_logits + self.shallow_head(shallow)