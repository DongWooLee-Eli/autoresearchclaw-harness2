"""CIFAR-10 classifier with multiscale training-set whitening."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(F.gelu(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.whiten_wide = nn.Conv2d(3, 32, 4, padding=2)
        self.whiten_wide.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten_wide.bias)
        self.groups = nn.ModuleList(
            (ConvGroup(56, 48), ConvGroup(48, 96), ConvGroup(96, 128))
        )
        channels = 48 + 96 + 128
        self.classifier = nn.Linear(5 * channels, 10)
        self.spatial_classifier = nn.Linear(16 * channels, 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        self._fit_filters(self.whiten, images, stride=2, ridge=0.01)
        self._fit_filters(self.whiten_wide, images, stride=4, ridge=0.04)

    @staticmethod
    def _fit_filters(layer, images, stride, ridge):
        size = layer.kernel_size[0]
        dim = 3 * size * size
        covariance = images.new_zeros(dim, dim)
        count = 0
        for batch in images.split(256):
            patches = F.unfold(batch, kernel_size=size, stride=stride)
            patches = patches.transpose(1, 2).reshape(-1, dim)
            covariance.addmm_(patches.T, patches)
            count += len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance / count)
        components = layer.out_channels // 2
        scale = (eigenvalues[-components:].clamp_min(0) + ridge).rsqrt()
        filters = (eigenvectors[:, -components:].T * scale[:, None]).reshape(
            components, 3, size, size
        )
        layer.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        fine = F.gelu(self.whiten(x))
        wide = F.gelu(self.whiten_wide(x))
        x = torch.cat((fine, 0.7 * wide), dim=1)
        features = []
        details = []
        for group, pool_size in zip(self.groups, (8, 4, 2)):
            x = group(x)
            grid = F.avg_pool2d(x, pool_size // 2)
            quadrants = F.avg_pool2d(grid, 2)
            upsampled = quadrants.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            features.append(quadrants.flatten(1))
            features.append(0.5 * x.amax(dim=(2, 3)))
            details.append((grid - upsampled).flatten(1))
        return self.classifier(torch.cat(features, dim=1)) + self.spatial_classifier(
            torch.cat(details, dim=1)
        )