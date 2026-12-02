"""Compact CIFAR-10 classifier with a frozen patch-whitening stem."""
import torch
from torch import nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ceil_mode=False):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=ceil_mode),
            nn.BatchNorm2d(out_channels, momentum=0.5),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.5),
        )

    def forward(self, x):
        pooled = self.downsample(x)
        return F.gelu(pooled + 0.5 * self.refine(F.gelu(pooled)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.features = nn.Sequential(
            ConvBlock(24, 48, ceil_mode=True),
            ConvBlock(48, 96),
            ConvBlock(96, 192),
        )
        self.classifier = nn.Linear(192 * 4, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        # Fit the covariance using only the 5,000 training images.
        total = images.new_zeros(12)
        second_moment = images.new_zeros(12, 12)
        count = 0
        for batch in images.split(256):
            patches = F.unfold(batch, kernel_size=2, stride=2)
            patches = patches.transpose(1, 2).reshape(-1, 12)
            total += patches.sum(dim=0)
            second_moment.addmm_(patches.T, patches)
            count += patches.shape[0]
        mean = total / count
        covariance = second_moment / count - torch.outer(mean, mean)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, images):
        features = self.features(self.whiten(images))
        pooled = F.avg_pool2d(features, 2)
        return self.classifier(pooled.flatten(1))