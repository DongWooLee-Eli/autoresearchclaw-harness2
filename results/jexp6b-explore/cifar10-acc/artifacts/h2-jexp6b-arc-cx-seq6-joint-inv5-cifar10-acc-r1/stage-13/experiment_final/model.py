"""Compact residual CNN with a training-set patch whitening stem."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Smooth the inference statistics across more of the small training batches.
BN_MOMENTUM = 0.03

class Stage(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.expand = nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(channels, momentum=BN_MOMENTUM)
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels, momentum=BN_MOMENTUM),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels, momentum=BN_MOMENTUM),
        )

    def forward(self, x):
        x = F.gelu(self.norm(self.pool(self.expand(x))))
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Linear(512, 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images[:1024].contiguous(), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = F.gelu(self.stem(x)[:, :, :-1, :-1])
        x = self.features(x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled)