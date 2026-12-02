"""Compact residual classifier for CIFAR-10."""
import torch
from torch import nn

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(out_channels)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.GELU()
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, x):
        x = self.activation(self.norm(self.pool(self.conv(x))))
        return self.activation(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, padding=1, padding_mode="reflect")
        self.features = nn.Sequential(
            nn.GELU(),
            ConvGroup(54, 64),
            ConvGroup(64, 128),
            ConvGroup(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images[:1024].unfold(2, 3, 2).unfold(3, 3, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 27).double()
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(self.whiten(x))
        return self.classifier(x.amax(dim=(2, 3)))