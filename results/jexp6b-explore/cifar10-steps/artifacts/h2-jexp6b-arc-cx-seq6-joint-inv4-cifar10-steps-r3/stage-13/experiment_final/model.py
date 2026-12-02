"""Compact CIFAR-10 classifier with a train-fitted whitening stem."""

import torch
from torch import nn

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            conv_block(24, 64),
            conv_block(64, 96),
            conv_block(96, 128),
            nn.AvgPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 2 * 2, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches.double()
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = (patches.T @ patches) / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).to(images.device)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.whiten(x)[:, :, :32, :32]
        x = self.features(nn.functional.gelu(x))
        return self.classifier(x) * 0.25