"""Small CIFAR-10 classifier with a fixed patch-whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            conv(in_channels, out_channels),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            conv(out_channels, out_channels),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )

    def forward(self, features):
        shortcut = self.downsample(features)
        return F.gelu(self.refine(shortcut) + 0.5 * shortcut)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("patch_weight", torch.zeros(27, 3, 3, 3))
        self.register_buffer("patch_bias", torch.zeros(27))
        self.features = nn.Sequential(
            ResidualBlock(54, 64),
            ResidualBlock(64, 128),
            ResidualBlock(128, 192),
        )
        self.classifier = nn.Linear(192, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        total = self.patch_bias.new_zeros(27)
        gram = self.patch_weight.new_zeros(27, 27)
        count = 0
        for batch in images.split(128):
            patches = F.unfold(batch.contiguous(), kernel_size=3, stride=2)
            patches = patches.transpose(1, 2).reshape(-1, 27)
            total += patches.sum(dim=0)
            gram += patches.T @ patches
            count += patches.size(0)

        mean = total / count
        covariance = gram / count - mean.outer(mean)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.001).rsqrt()[:, None]
        self.patch_weight.copy_(filters.reshape_as(self.patch_weight))
        self.patch_bias.copy_(-(filters @ mean))

    def forward(self, images):
        images = F.pad(images, (1, 1, 1, 1), mode="replicate")
        patches = F.conv2d(images, self.patch_weight, self.patch_bias)
        features = self.features(F.gelu(torch.cat((patches, -patches), dim=1)))
        pooled = features.amax(dim=(2, 3)) + features.mean(dim=(2, 3))
        return self.classifier(pooled) * 0.25