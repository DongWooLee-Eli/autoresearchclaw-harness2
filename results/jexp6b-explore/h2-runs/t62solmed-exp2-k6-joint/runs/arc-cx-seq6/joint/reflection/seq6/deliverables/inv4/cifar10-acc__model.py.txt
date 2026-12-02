"""Compact convolutional classifier for 32-by-32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.1)

    def forward(self, x):
        return F.gelu(x + self.residual(x))

def conv_stage(in_channels, out_channels, depth):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        *(ResidualBlock(out_channels) for _ in range(depth)),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2, bias=False)
        self.whitening.weight.requires_grad_(False)
        self.stage1 = conv_stage(24, 96, depth=1)
        self.stage2 = conv_stage(96, 192, depth=2)
        self.stage3 = conv_stage(192, 384, depth=2)
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(192 + 5 * 384, 10),
        )

    @torch.no_grad()
    def initialize_whitening(self, train_images):
        patches = F.unfold(train_images[:1024], 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whitening.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, images):
        images = F.pad(images, (0, 1, 0, 1), mode="reflect")
        early = self.stage1(F.gelu(self.whitening(images)))
        middle = self.stage2(early)
        late = self.stage3(middle)
        pooled = torch.cat(
            (
                middle.mean((2, 3)),
                late.amax((2, 3)),
                F.avg_pool2d(late, kernel_size=2).flatten(1),
            ),
            dim=1,
        )
        return self.classifier(pooled)