"""Compact CNN with a training-set patch whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.3),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.3),
        )

    def forward(self, x):
        shortcut = self.downsample(x)
        residual = self.refine(F.gelu(shortcut))
        return F.gelu((shortcut + residual) * (2 ** -0.5))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        self.groups = nn.Sequential(
            ConvGroup(24, 96),
            ConvGroup(96, 192),
            ConvGroup(192, 256),
        )
        self.classifier = nn.Linear(256, 10, bias=False)

    @torch.no_grad()
    def init_whitening(self, images):
        # Use disjoint 2x2 patches from a sample of the training split.
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(1e-4).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))
        self.whiten.bias.zero_()

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        x = self.groups(x)
        return self.classifier(x.amax(dim=(2, 3))) * 0.35