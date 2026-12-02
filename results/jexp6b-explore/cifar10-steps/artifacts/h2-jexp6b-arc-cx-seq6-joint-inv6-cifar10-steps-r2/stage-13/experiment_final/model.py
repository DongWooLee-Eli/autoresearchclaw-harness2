"""Compact convolutional classifier with a train-fitted whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.project_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        nn.init.constant_(self.refine_norm.weight, 0.5)

    def forward(self, x):
        base = self.project_norm(F.max_pool2d(self.project(x), 2))
        residual = self.refine_norm(self.refine(F.gelu(base)))
        return F.gelu(base + residual)

class CNN(nn.Module):
    def __init__(self, whitening_weight, whitening_bias):
        super().__init__()
        stem_channels = whitening_weight.size(0)
        self.whiten = nn.Conv2d(3, stem_channels, 3, padding=1)
        with torch.no_grad():
            self.whiten.weight.copy_(whitening_weight)
            self.whiten.bias.copy_(whitening_bias)
        self.whiten.requires_grad_(False)

        widths = (stem_channels, 64, 128, 256)
        self.blocks = nn.Sequential(
            *(
                ResidualStage(in_channels, out_channels)
                for in_channels, out_channels in zip(widths, widths[1:])
            )
        )
        self.head = nn.Linear(widths[-1] * 5, 10)
        self.shallow_head = nn.Linear((widths[1] + widths[2]) * 5, 10, bias=False)

    @staticmethod
    def pool_features(x):
        spatial = F.adaptive_avg_pool2d(x, 2).flatten(1)
        strongest = 0.5 * x.amax(dim=(2, 3))
        return torch.cat((spatial, strongest), dim=1)

    def forward(self, x):
        stem = F.gelu(self.whiten(x))
        early = self.blocks[0](stem)
        middle = self.blocks[1](early)
        final = self.blocks[2](middle)
        deep_logits = self.head(self.pool_features(final))
        shallow_features = torch.cat((self.pool_features(early), self.pool_features(middle)), dim=1)
        return deep_logits + 0.5 * self.shallow_head(shallow_features)

@torch.no_grad()
def fit_whitening(images):
    """Fit sign-paired PCA filters on 3-by-3 training patches."""
    patches = F.unfold(images[:1024].permute(0, 3, 1, 2), 3, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 27)
    mean = patches.mean(dim=0)
    centered = patches - mean
    covariance = centered.T @ centered / centered.size(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None]
    filters = torch.cat((filters, -filters))
    return filters.reshape(54, 3, 3, 3), -(filters @ mean)