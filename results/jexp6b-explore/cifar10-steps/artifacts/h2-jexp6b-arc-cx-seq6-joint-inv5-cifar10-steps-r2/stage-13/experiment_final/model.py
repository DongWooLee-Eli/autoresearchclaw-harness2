"""CIFAR-10 classifier with a whitening stem and multiscale logits."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.requires_grad_(False)
        self.block1 = conv_block(24, 64)
        self.block2 = conv_block(64, 128)
        self.block3 = conv_block(128, 128)
        self.classifier = nn.Linear(128, 10)
        self.spatial_pool = nn.AdaptiveAvgPool2d(2)
        self.early_classifier = nn.Sequential(
            nn.LayerNorm(64 * 4, elementwise_affine=False),
            nn.Linear(64 * 4, 10, bias=False),
        )
        self.middle_classifier = nn.Sequential(
            nn.LayerNorm(128 * 4, elementwise_affine=False),
            nn.Linear(128 * 4, 10, bias=False),
        )

    @torch.no_grad()
    def fit_stem(self, images):
        # Sample patches with a fixed stride to fit a 12-D covariance.
        patches = F.unfold(images.contiguous(), kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        early = self.block1(F.gelu(self.stem(x)))
        middle = self.block2(early)
        deep = self.block3(middle)
        early_logits = self.early_classifier(self.spatial_pool(early).flatten(1))
        middle_logits = self.middle_classifier(self.spatial_pool(middle).flatten(1))
        deep_logits = self.classifier(deep.amax(dim=(2, 3)))
        return deep_logits + 0.5 * (early_logits + middle_logits)