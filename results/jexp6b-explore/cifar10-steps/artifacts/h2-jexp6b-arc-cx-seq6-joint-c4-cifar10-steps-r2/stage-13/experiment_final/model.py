import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(features + self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.whiten.requires_grad_(False)
        self.groups = nn.ModuleList((
            ConvGroup(24, 64),
            ConvGroup(64, 128),
            ConvGroup(128, 192),
        ))
        self.classifier = nn.Linear(4 * (64 + 128 + 192), 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2).transpose(1, 2).reshape(-1, 12)
        patches -= patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, images):
        features = F.gelu(self.whiten(images))
        pooled = []
        for group in self.groups:
            features = group(features)
            pooled.append(F.adaptive_avg_pool2d(features, 2).flatten(1))
        return self.classifier(torch.cat(pooled, dim=1)) * 0.5