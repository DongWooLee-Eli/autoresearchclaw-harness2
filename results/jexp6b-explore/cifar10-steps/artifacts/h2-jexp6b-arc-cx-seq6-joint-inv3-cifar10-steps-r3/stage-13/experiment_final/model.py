"""CIFAR-10 classifier with a whitening stem, residual blocks, and multiscale readout."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, x):
        features = self.project(x)
        return features + F.gelu(self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3, bias=False)
        self.stem.weight.requires_grad_(False)
        self.blocks = nn.Sequential(
            ConvBlock(54, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 128),
        )
        self.classifier = nn.Linear(128, 10)
        self.spatial_readout = nn.Linear(16 * 48 + 4 * (96 + 128), 10, bias=False)
        nn.init.zeros_(self.spatial_readout.weight)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images, kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        x = F.gelu(self.stem(x))
        x = self.blocks[0](x)
        # Keep a finer grid for shallow features and scale its larger contribution.
        spatial = [0.5 * F.adaptive_avg_pool2d(x, 4).flatten(1)]
        for index in (1, 2):
            x = self.blocks[index](x)
            spatial.append(F.adaptive_avg_pool2d(x, 2).flatten(1))
        peak_logits = self.classifier(x.amax(dim=(2, 3)))
        spatial_logits = self.spatial_readout(torch.cat(spatial, dim=1))
        return 0.25 * (peak_logits + spatial_logits)