"""Multiscale residual CNN with a 3-by-3 patch-whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.25),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.25),
        )

    def forward(self, inputs):
        base = self.downsample(inputs)
        refinement = self.refine(F.gelu(base))
        return F.gelu((base + refinement) * (2.0 ** -0.5))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            ConvGroup(48, 64),
            ConvGroup(64, 128),
            ConvGroup(128, 160),
        )
        self.classifier = nn.Linear((64 + 128 + 160) * 4, 10)
        nn.init.normal_(self.classifier.weight, std=0.010)
        nn.init.zeros_(self.classifier.bias)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=3, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

        # Keep the 24 highest-variance directions and both response signs.
        components = self.whiten.out_channels // 2
        scales = (eigenvalues[-components:].clamp_min(0) + 0.025).rsqrt()
        filters = eigenvectors[:, -components:].T * scales[:, None]
        filters = filters.reshape(components, 3, 3, 3)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, inputs):
        shallow = self.features[0](F.gelu(self.whiten(inputs)))
        middle = self.features[1](shallow)
        deep = self.features[2](middle)
        pooled = torch.cat(
            (
                0.5 * F.avg_pool2d(shallow, 8),
                F.avg_pool2d(middle, 4),
                F.avg_pool2d(deep, 2),
            ),
            dim=1,
        )
        return self.classifier(pooled.flatten(1))