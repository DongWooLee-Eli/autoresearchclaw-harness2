"""Residual CIFAR-10 classifier with training-fitted patch whitening."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        nn.init.constant_(self.norm2.weight, 0.1)

    def forward(self, x):
        residual = F.gelu(self.norm1(self.conv1(x)))
        return x + self.norm2(self.conv2(residual))

def stage(in_channels, out_channels, depth):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        *(ResidualBlock(out_channels) for _ in range(depth)),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stem[0].requires_grad_(False)
        self.stage1 = stage(24, 96, depth=1)
        self.stage2 = stage(96, 192, depth=2)
        self.stage3 = stage(192, 384, depth=2)

        width = 192 + 2 * 384
        self.pool_norm = nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(0.12)
        self.classifier = nn.Linear(width, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        covariance = torch.zeros(12, 12, device=images.device)
        patch_sum = torch.zeros(12, device=images.device)
        count = 0

        for batch in images.split(250):
            for row in range(2):
                for col in range(2):
                    patches = F.unfold(batch[:, :, row:, col:], kernel_size=2, stride=2)
                    patches = patches.transpose(1, 2).reshape(-1, 12)
                    covariance.addmm_(patches.T, patches)
                    patch_sum += patches.sum(dim=0)
                    count += len(patches)

        patch_mean = patch_sum / count
        covariance = covariance / count - torch.outer(patch_mean, patch_mean)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        scales = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
        filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
        self.stem[0].weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, images):
        early = self.stage1(self.stem(images))
        middle = self.stage2(early)
        final = self.stage3(middle)
        pooled = torch.cat(
            (middle.mean(dim=(2, 3)), final.mean(dim=(2, 3)), final.amax(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(self.dropout(self.pool_norm(pooled)))