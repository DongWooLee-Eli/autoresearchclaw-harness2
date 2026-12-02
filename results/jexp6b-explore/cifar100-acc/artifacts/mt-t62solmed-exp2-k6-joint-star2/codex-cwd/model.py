"""Residual convolutional classifier for CIFAR-100."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.conv(x) + self.skip(x))


class ResidualRefinement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )
        # Start each added block as an identity.
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return x + self.branch(x)


class ClassifierBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine_features = nn.Sequential(
            ResidualStage(96, 192),
            ResidualRefinement(192),
        )
        self.deep_features = nn.Sequential(
            ResidualStage(192, 384),
            ResidualRefinement(384),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * (192 + 384)),
            nn.Linear(2 * (192 + 384), 100),
        )

    def forward(self, x):
        fine = self.fine_features(x)
        coarse = self.deep_features(fine)
        pooled = torch.cat(
            (
                fine.mean(dim=(2, 3)),
                fine.amax(dim=(2, 3)),
                coarse.mean(dim=(2, 3)),
                coarse.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(pooled)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, kernel_size=2).requires_grad_(False)
        self.features = nn.Sequential(
            nn.Conv2d(24, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResidualStage(64, 96),
        )
        self.branches = nn.ModuleList((ClassifierBranch(), ClassifierBranch()))

    @torch.no_grad()
    def fit_whitening(self, images):
        # Estimate the RGB covariance of 2x2 patches in normalized training images.
        patches = F.unfold(images.permute(0, 3, 1, 2), kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = (eigenvalues.clamp_min(0) + 0.005).rsqrt().unsqueeze(1) * eigenvectors.T
        # Encode both signs before the first nonlinearity.
        filters = torch.cat((filters, -filters), dim=0)
        self.whitening.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whitening.bias.copy_(-(filters @ mean))

    def forward(self, x, return_branches=False):
        x = F.pad(x, (0, 1, 0, 1), mode="replicate")
        x = F.gelu(self.whitening(x))
        x = self.features(x)
        logits = torch.stack([branch(x) for branch in self.branches])
        return logits if return_branches else logits.mean(dim=0)
