"""Residual CIFAR classifier with patch whitening and spatial attention."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.GELU(),
            nn.Conv2d(channels // 8, channels, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        return x * (2.0 * self.gate(x.mean(dim=(2, 3), keepdim=True)).sigmoid())

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, attention=False):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels)
        self.conv2 = conv_bn(out_channels, out_channels)
        nn.init.constant_(self.conv2[-1].weight, 0.2)
        self.attention = ChannelAttention(out_channels) if attention else nn.Identity()
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        residual = self.conv2(F.gelu(self.conv1(x)))
        return F.gelu(self.attention(residual) + self.skip(x))

class SpatialAttention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.project = nn.Linear(channels, channels)
        nn.init.zeros_(self.project.bias)
        nn.init.normal_(self.project.weight, std=0.01)

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = (x + self.position(x)).flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens)).reshape(
            batch, height * width, 3, self.heads, channels // self.heads
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch, height * width, channels)
        residual = self.project(attended).transpose(1, 2).reshape_as(x)
        return x + residual

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.GELU(),
            conv_bn(24, 64),
            nn.GELU(),
            nn.MaxPool2d(2, ceil_mode=True),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(64, 112),
            ResidualBlock(112, 112),
            nn.MaxPool2d(2),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(112, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192, attention=True),
            SpatialAttention(192),
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(192, 320),
            ResidualBlock(320, 320, attention=True),
        )
        self.auxiliary = nn.Sequential(
            nn.BatchNorm1d(384),
            nn.Linear(384, 100),
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(192 + 5 * 320),
            nn.Dropout(0.18),
            nn.Linear(192 + 5 * 320, 100),
        )

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance.cpu())
        filters = vectors.T / (values.clamp_min(0) + 0.008).sqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x, return_auxiliary=False):
        x = self.stage1(self.stem(self.whiten(x)))
        mid = self.stage2(x)
        x = self.stage3(mid)
        mid_mean = mid.mean(dim=(2, 3))
        pooled = torch.cat(
            (mid_mean, F.avg_pool2d(x, 2).flatten(1), x.amax(dim=(2, 3))),
            dim=1,
        )
        logits = self.classifier(pooled)
        if return_auxiliary:
            mid_features = torch.cat((mid_mean, mid.amax(dim=(2, 3))), dim=1)
            return logits, self.auxiliary(mid_features)
        return logits