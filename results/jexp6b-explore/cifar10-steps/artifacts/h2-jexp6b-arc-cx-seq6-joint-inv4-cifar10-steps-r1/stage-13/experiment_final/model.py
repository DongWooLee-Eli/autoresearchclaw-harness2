"""Small CIFAR-10 CNN with a train-set patch whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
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
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        nn.init.zeros_(self.stem.bias)
        self.features = nn.Sequential(
            ConvBlock(24, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 192),
        )
        self.classifier = nn.Linear(192, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].float(), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape_as(self.stem.weight)
        self.stem.weight.copy_(filters)

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        return self.classifier(x.amax(dim=(2, 3))) * 0.5