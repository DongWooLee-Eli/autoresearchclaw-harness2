"""Compact multiscale CNN for CIFAR-10."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, downsample, stride=1):
        super().__init__()
        self.project = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()
        self.norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, x):
        x = F.gelu(self.norm(self.pool(self.project(x))))
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.low = Block(24, 64, downsample=True, stride=2)
        self.mid = Block(64, 128, downsample=True)
        self.high = Block(128, 192, downsample=False)
        self.classifier = nn.Linear(64 + 128 + 4 * 192, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        # Estimate the local color and edge covariance on training patches.
        patches = F.unfold(images.cpu(), kernel_size=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        low = self.low(F.relu(self.whiten(x)))
        mid = self.mid(low)
        high = self.high(mid)
        features = torch.cat(
            (low.mean((2, 3)), mid.mean((2, 3)), F.avg_pool2d(high, 2).flatten(1)),
            dim=1,
        )
        return self.classifier(features)