"""Residual CIFAR-10 classifier initialized with training-set patch whitening."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class WhiteningStem(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        with torch.no_grad():
            patches = F.unfold(
                train_images[:1024].contiguous(), kernel_size=2, stride=2
            )
            patches = patches.transpose(1, 2).reshape(-1, 12)
            patches = patches - patches.mean(dim=0)
            covariance = (patches.T @ patches) / patches.shape[0]
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            scales = (eigenvalues.clamp_min(0.0) + 0.02).rsqrt()
            filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
            weights = torch.cat((filters, -filters), dim=0)
        self.weight = nn.Parameter(weights)

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        return F.gelu(F.conv2d(x, self.weight))

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        self.whitening = WhiteningStem(train_images)
        self.features = nn.Sequential(
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Linear(256, 10)
        self.pooling_adjustment = nn.Parameter(torch.zeros(10, 256))

    def forward(self, x):
        x = self.features(self.whitening(x))
        mean = x.mean(dim=(2, 3))
        maximum = x.amax(dim=(2, 3))
        # Start with equal pooling weights and let each class learn its own balance.
        pooled = 0.5 * (mean + maximum)
        difference = 0.5 * (maximum - mean)
        return self.classifier(pooled) + F.linear(difference, self.pooling_adjustment)