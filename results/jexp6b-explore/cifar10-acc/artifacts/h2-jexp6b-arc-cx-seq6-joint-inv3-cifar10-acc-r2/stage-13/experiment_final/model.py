"""Residual convolutional classifier for 32-by-32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_norm(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = conv_norm(in_channels, out_channels)
        self.residual = nn.Sequential(
            conv_norm(out_channels, out_channels),
            nn.GELU(),
            conv_norm(out_channels, out_channels),
        )

    def forward(self, x):
        x = F.gelu(F.max_pool2d(self.project(x), 2))
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.whitening.weight.requires_grad_(False)
        self.features = nn.Sequential(
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Fit PCA whitening to non-overlapping RGB patches from training images.
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / patches.shape[0]
        variances, basis = torch.linalg.eigh(covariance.cpu())
        scales = (variances.clamp_min(0) + 0.005).rsqrt()
        filters = (basis.T * scales[:, None]).reshape(12, 3, 2, 2)
        # Keep both polarities available after GELU.
        self.whitening.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = F.gelu(self.whitening(x))
        return self.classifier(self.features(x).amax(dim=(2, 3)))