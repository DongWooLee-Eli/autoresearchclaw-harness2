import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGroup(nn.Sequential):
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
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            ConvGroup(24, 64),
            ConvGroup(64, 128),
            ConvGroup(128, 256),
        )
        self.classifier = nn.Linear(256, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        centered = patches - patches.mean(dim=0)
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        features = self.features(self.whiten(x))
        return self.classifier(features.amax(dim=(2, 3)))