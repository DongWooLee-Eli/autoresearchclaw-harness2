"""Residual CNN with a fixed whitening stem and multiscale readout."""

import torch
from torch import nn

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)
        self.activation = nn.GELU()

    def forward(self, images):
        features = self.downsample(images)
        return self.activation(features + self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, padding=1)
        self.whiten.requires_grad_(False)
        self.stem_activation = nn.GELU()
        self.groups = nn.ModuleList(
            [ConvGroup(54, 48), ConvGroup(48, 96), ConvGroup(96, 128)]
        )
        self.stem_pool = nn.AvgPool2d(8)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        descriptor_size = 54 * 16 + (48 + 96 + 128) * 4
        self.descriptor_norm = nn.BatchNorm1d(
            descriptor_size, eps=0.01, momentum=0.2, affine=False
        )
        self.classifier = nn.Linear(descriptor_size, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 3, 3).unfold(3, 3, 3)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 27)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(54, 3, 3, 3))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, images):
        features = self.stem_activation(self.whiten(images))
        pooled = [self.stem_pool(features).flatten(1)]
        for group in self.groups:
            features = group(features)
            pooled.append(self.pool(features).flatten(1))
        descriptor = torch.cat(pooled, dim=1).float()
        return self.classifier(self.descriptor_norm(descriptor))