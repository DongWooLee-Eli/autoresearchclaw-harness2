"""Residual CIFAR-10 CNN with mixed pooling and multiscale classification."""

import torch
from torch import nn
from torch.nn import functional as F

class MixedPool2d(nn.Module):
    def forward(self, x):
        maxima = F.max_pool2d(x, kernel_size=2)
        averages = F.avg_pool2d(x, kernel_size=2)
        return torch.lerp(maxima, averages, 0.25)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pool):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            pool,
            nn.BatchNorm2d(out_channels, momentum=0.3),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.3),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, x):
        shortcut = self.project(x)
        return F.gelu(shortcut + self.refine(F.gelu(shortcut)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        patch_features = 3 * 2 * 2
        stem_channels = 2 * patch_features
        self.whiten = nn.Conv2d(3, stem_channels, kernel_size=2)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(stem_channels, 64, MixedPool2d()),
            ConvBlock(64, 128, MixedPool2d()),
            ConvBlock(128, 192, nn.MaxPool2d(2)),
        )
        self.classifier = nn.Linear(192, 10, bias=False)
        self.spatial_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.spatial_classifier = nn.Linear(4 * (64 + 128 + 192), 10, bias=False)
        self.stem_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.stem_classifier = nn.Linear(16 * stem_channels, 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)
        nn.init.zeros_(self.stem_classifier.weight)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = (patches.T @ patches) / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x, return_features=False):
        x = F.gelu(self.whiten(x))
        stem_logits = self.stem_classifier(self.stem_pool(x).flatten(1))
        spatial_features = []
        for block in self.features:
            x = block(x)
            spatial_features.append(self.spatial_pool(x).flatten(1))

        pooled = 0.75 * x.amax(dim=(2, 3)) + 0.25 * x.mean(dim=(2, 3))
        spatial_logits = self.spatial_classifier(torch.cat(spatial_features, dim=1))
        logits = self.classifier(pooled) + 0.25 * spatial_logits + 0.25 * stem_logits
        if return_features:
            return logits, pooled
        return logits