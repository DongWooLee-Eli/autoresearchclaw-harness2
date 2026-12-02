"""CIFAR-10 classifier with 3x3 patch whitening and residual refinement."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    layers.extend((nn.BatchNorm2d(out_channels, momentum=0.15), nn.GELU()))
    return nn.Sequential(*layers)

class ResidualRefinement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(channels, momentum=0.15)

    def forward(self, x):
        return F.gelu(x + 0.75 * self.norm(self.conv(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_block(self.whiten.out_channels, 64, pool=True),
            conv_block(64, 128, pool=True),
            ResidualRefinement(128),
            conv_block(128, 192, pool=True),
            ResidualRefinement(192),
        )
        self.classifier = nn.Linear(192, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=self.whiten.kernel_size)
        patches = patches.transpose(1, 2).reshape(-1, patches.size(1)).double()
        patches -= patches.mean(dim=0)
        covariance = (patches.T @ patches / patches.size(0)).cpu()
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T / (eigenvalues + 0.005).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).reshape_as(self.whiten.weight)
        self.whiten.weight.copy_(filters)

    def forward(self, images, return_features=False):
        features = self.features(self.whiten(images))
        pooled = 0.5 * (features.amax(dim=(2, 3)) + features.mean(dim=(2, 3)))
        logits = self.classifier(pooled)
        if return_features:
            return logits, pooled
        return logits