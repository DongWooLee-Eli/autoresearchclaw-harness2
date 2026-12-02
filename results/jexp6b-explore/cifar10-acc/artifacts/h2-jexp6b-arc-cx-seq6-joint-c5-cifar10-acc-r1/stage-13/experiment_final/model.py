"""Compact residual classifier for CIFAR-10."""
import torch
from torch import nn

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.25)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.down(x)
        return self.activation(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        center = patches.mean(dim=0)
        patches = patches - center
        covariance = (patches.T @ patches) / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ center))

    def forward(self, x):
        x = self.features(self.whiten(x))
        pooled = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(pooled)