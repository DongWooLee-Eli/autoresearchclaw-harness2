"""Compact CIFAR-10 classifier with a fixed patch-whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_block(24, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 192),
            conv_block(192, 192),
            nn.MaxPool2d(2),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Linear(192 * 2 * 2, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(self.whiten(x))
        return self.classifier(x.flatten(1))