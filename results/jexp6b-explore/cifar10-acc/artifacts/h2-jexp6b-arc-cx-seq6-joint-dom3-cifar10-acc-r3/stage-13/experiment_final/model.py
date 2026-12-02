"""Compact convolutional classifier for CIFAR-10."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.mix = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.norm3.weight, 0.25)

    def forward(self, x):
        x = F.gelu(self.norm1(F.max_pool2d(self.project(x), 2)))
        residual = F.gelu(self.norm2(self.refine(x)))
        return F.gelu(x + self.norm3(self.mix(residual)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.blocks = nn.Sequential(
            ConvBlock(24, 224),
            ConvBlock(224, 448),
            ConvBlock(448, 896),
        )
        self.classifier = nn.Linear(448 + 896, 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        centered = patches - patches.mean(dim=0)
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))
        self.stem.bias.zero_()

    def forward(self, x):
        x = self.blocks[0](F.gelu(self.stem(x)))
        middle = self.blocks[1](x)
        final = self.blocks[2](middle)
        context = middle.mean(dim=(2, 3))
        pooled = 0.75 * final.amax(dim=(2, 3)) + 0.25 * final.mean(dim=(2, 3))
        return self.classifier(torch.cat((context, pooled), dim=1))