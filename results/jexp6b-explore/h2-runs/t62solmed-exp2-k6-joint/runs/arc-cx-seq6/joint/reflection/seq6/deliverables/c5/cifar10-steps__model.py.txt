"""Compact CIFAR-10 classifier with a train-fitted whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.requires_grad_(False)
        self.stages = nn.ModuleList([
            Stage(24, 48),
            Stage(48, 96),
            Stage(96, 128),
        ])
        self.head = nn.Linear((48 + 96 + 128) * 5, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        # A regularized eigendecomposition scales color and edge responses.
        patches = F.unfold(images[:1024].float().contiguous(), 2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        mean = patches.mean(dim=0)
        patches -= mean
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.0025).sqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean.cpu()))

    def forward(self, x):
        x = F.gelu(self.stem(x))
        summaries = []
        for stage in self.stages:
            x = stage(x)
            spatial = F.avg_pool2d(x, x.shape[-1] // 2).flatten(1)
            strongest = 0.5 * x.amax(dim=(2, 3))
            summaries.extend((spatial, strongest))
        return self.head(torch.cat(summaries, dim=1))