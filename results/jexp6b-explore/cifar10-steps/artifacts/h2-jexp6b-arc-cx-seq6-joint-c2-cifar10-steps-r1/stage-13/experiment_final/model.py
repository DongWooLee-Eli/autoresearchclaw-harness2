"""Compact CIFAR-10 classifier with a frozen patch-whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, x):
        pooled = self.downsample(x)
        return F.gelu(pooled + 0.5 * self.refine(F.gelu(pooled)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, padding=1, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stage1 = ConvBlock(54, 48)
        self.stage2 = ConvBlock(48, 96)
        self.stage3 = ConvBlock(96, 192)
        self.head = nn.Linear(48 * 16 + (96 + 192) * 4, 10)
        self.patch_head = nn.Linear(54 * 16, 10, bias=False)
        nn.init.zeros_(self.patch_head.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].float(), kernel_size=3, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.015).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        patches = F.gelu(self.whiten(x))
        fine = self.stage1(patches)
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        features = (
            F.avg_pool2d(fine, 4).flatten(1),
            F.avg_pool2d(middle, 4).flatten(1),
            F.avg_pool2d(coarse, 2).flatten(1),
        )
        patch_summary = F.avg_pool2d(patches, 8).flatten(1)
        patch_summary = F.layer_norm(patch_summary, (self.patch_head.in_features,))
        return self.head(torch.cat(features, dim=1)) + 0.5 * self.patch_head(patch_summary)