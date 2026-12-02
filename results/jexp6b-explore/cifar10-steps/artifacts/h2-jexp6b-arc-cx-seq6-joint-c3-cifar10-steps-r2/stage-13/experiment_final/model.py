"""Whitened CIFAR-10 classifier with a multiscale spatial head."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Conv2d(
            out_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        nn.init.constant_(self.refine_norm.weight, 0.5)

    def forward(self, x):
        pooled = self.downsample(x)
        return F.gelu(pooled + self.refine_norm(self.refine(pooled)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        low_channels, middle_channels, high_channels = 64, 128, 256
        self.low = ConvGroup(24, low_channels)
        self.middle = ConvGroup(low_channels, middle_channels, dilation=2)
        self.high = ConvGroup(middle_channels, high_channels)
        self.classifier = nn.Linear(4 * middle_channels + 5 * high_channels, 10)
        self.auxiliary = nn.Linear(16 * low_channels + 4 * middle_channels, 10)
        nn.init.zeros_(self.auxiliary.weight)
        nn.init.zeros_(self.auxiliary.bias)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images.detach().cpu().float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x, return_auxiliary=False):
        low = self.low(F.gelu(self.whiten(x)))
        middle = self.middle(low)
        high = self.high(middle)
        middle_grid = F.adaptive_avg_pool2d(middle, 2).flatten(1)
        high_grid = F.adaptive_avg_pool2d(high, 2).flatten(1)
        high_peaks = high.amax(dim=(2, 3))
        features = torch.cat((middle_grid, high_grid, high_peaks), dim=1).float()
        features = F.layer_norm(features, (features.shape[1],))
        main_logits = self.classifier(features).float() / math.sqrt(2)

        low_grid = F.adaptive_avg_pool2d(low, 4).flatten(1)
        shallow = torch.cat((low_grid, middle_grid), dim=1).float()
        shallow = F.layer_norm(shallow, (shallow.shape[1],))
        auxiliary_logits = self.auxiliary(shallow).float() / math.sqrt(8)

        logits = main_logits + 0.25 * auxiliary_logits
        if return_auxiliary:
            return logits, auxiliary_logits
        return logits