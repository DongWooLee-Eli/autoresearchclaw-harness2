"""Small CIFAR-10 classifier with a training-fitted whitening stem."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 2, ceil_mode=True)
        x = F.gelu(self.norm1(x))
        return F.gelu(x + self.norm2(self.conv2(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 12, 2)
        self.whiten.requires_grad_(False)
        self.groups = nn.Sequential(
            ConvGroup(24, 48),
            ConvGroup(48, 96),
            ConvGroup(96, 192),
        )
        self.head = nn.Linear(192 * 4, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        mean = patches.mean(dim=0)
        patches -= mean
        covariance = (patches.T @ patches) / patches.size(0)
        variances, directions = torch.linalg.eigh(covariance)
        filters = directions.T / (variances.clamp_min(0) + 0.01).sqrt()[:, None]
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.whiten(x)
        x = F.gelu(torch.cat((x, -x), dim=1))
        x = self.groups(x)
        return self.head(F.avg_pool2d(x, 2).flatten(1))