"""Compact convolutional classifier with a train-split whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def stage(in_channels, out_channels):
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
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(stage(24, 96), stage(96, 192), stage(192, 384))
        self.head = nn.Linear(384, 10, bias=False)

    @torch.no_grad()
    def initialize_stem(self, images):
        # Subsample 2x2 patches from the normalized training images.
        patches = F.unfold(images[:1000].float().contiguous(), 2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T / (values.clamp_min(0) + 0.01).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).reshape_as(self.stem.weight)
        self.stem.weight.copy_(filters)
        self.stem.bias.zero_()

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        return self.head(x.amax(dim=(2, 3)))