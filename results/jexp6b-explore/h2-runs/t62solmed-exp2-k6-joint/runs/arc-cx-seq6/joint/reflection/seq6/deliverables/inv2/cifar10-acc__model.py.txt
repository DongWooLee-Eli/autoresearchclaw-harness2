"""Compact residual classifier for 32-by-32 RGB images."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
        )
        self.refine = nn.Sequential(
            conv_block(out_channels, out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.downsample(x)
        return self.activation(x + self.refine(x))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        output_norm = nn.BatchNorm2d(channels)
        nn.init.zeros_(output_norm.weight)
        self.branch = nn.Sequential(
            conv_block(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            output_norm,
        )
        self.channel_gate = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.GELU(),
            nn.Linear(channels // 4, channels),
        )
        nn.init.zeros_(self.channel_gate[-1].weight)
        nn.init.zeros_(self.channel_gate[-1].bias)

    def forward(self, x):
        residual = self.branch(x)
        weights = 2 * self.channel_gate(x.mean(dim=(2, 3))).sigmoid()
        return x + residual * weights[:, :, None, None]

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2)
        self.whitening.weight.requires_grad_(False)
        self.activation = nn.GELU()
        self.stage1 = nn.Sequential(
            Stage(24, 64),
            ResidualBlock(64),
        )
        self.stage2 = nn.Sequential(
            Stage(64, 160),
            ResidualBlock(160),
        )
        self.stage3 = nn.Sequential(
            Stage(160, 320),
            ResidualBlock(320),
        )
        pooled_features = 4 * (160 + 320)
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_features),
            nn.Dropout(0.15),
            nn.Linear(pooled_features, 10),
        )

    @torch.no_grad()
    def fit_whitening(self, train_images):
        """Fit signed PCA filters to non-overlapping 2-by-2 RGB patches."""
        patches = train_images.unfold(1, 2, 2).unfold(2, 2, 2).reshape(-1, 12)
        patch_mean = patches.mean(dim=0)
        patches = patches - patch_mean
        covariance = patches.T @ patches / patches.size(0)
        variances, directions = torch.linalg.eigh(covariance)
        filters = directions.T * (variances.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whitening.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whitening.bias.copy_(-(filters @ patch_mean))

    def forward(self, x):
        x = self.activation(self.whitening(F.pad(x, (0, 1, 0, 1), mode="replicate")))
        mid = self.stage2(self.stage1(x))
        final = self.stage3(mid)
        mid_features = F.adaptive_avg_pool2d(mid, (2, 2)).flatten(1)
        final_features = F.adaptive_avg_pool2d(final, (2, 2)).flatten(1)
        return self.classifier(torch.cat((mid_features, final_features), dim=1))