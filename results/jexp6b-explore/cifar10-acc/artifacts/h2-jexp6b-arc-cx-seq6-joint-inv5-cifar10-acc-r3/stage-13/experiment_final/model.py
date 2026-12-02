"""Convolutional classifier for 32 x 32 RGB images."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, initial_scale):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.refine[-1].weight, initial_scale)

    def forward(self, features):
        return features + self.refine(features)

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = ResidualBlock(out_channels, initial_scale=0.2)

    def forward(self, images):
        return F.gelu(self.residual(self.downsample(images)))

class CNN(nn.Module):
    def __init__(self, training_images):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, kernel_size=2, padding=1, bias=False)
        with torch.no_grad():
            patches = F.unfold(
                training_images[:1024].float(), kernel_size=2, stride=4
            ).transpose(1, 2).reshape(-1, 12)
            patches = patches - patches.mean(dim=0)
            covariance = patches.T @ patches / (patches.shape[0] - 1)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
            filters = filters.reshape(12, 3, 2, 2)
            self.whitening.weight.copy_(torch.cat((filters, -filters), dim=0))
        self.whitening.requires_grad_(False)

        self.encoder = nn.Sequential(
            nn.GELU(),
            ResidualStage(24, 96),
            ResidualBlock(96, initial_scale=0.1),
            ResidualStage(96, 192),
            ResidualBlock(192, initial_scale=0.1),
        )
        self.final_stage = ResidualStage(192, 384)
        self.classifier = nn.Linear(192 + 2 * 384, 10)

    def forward(self, images):
        intermediate = self.encoder(self.whitening(images))
        features = self.final_stage(intermediate)
        pooled = torch.cat(
            (
                features.amax(dim=(2, 3)),
                features.mean(dim=(2, 3)),
                intermediate.mean(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(pooled)