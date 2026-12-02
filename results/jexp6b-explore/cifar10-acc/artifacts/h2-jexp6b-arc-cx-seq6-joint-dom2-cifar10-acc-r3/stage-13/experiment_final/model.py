"""CIFAR-10 classifier with patch whitening and multiscale feature fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // 8)
        self.expand = nn.Linear(channels // 8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        scale = 2.0 * self.expand(F.gelu(self.reduce(pooled))).sigmoid()
        return x * scale[:, :, None, None]

class ResidualBlock(nn.Module):
    def __init__(self, channels, gated):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.gate = ChannelGate(channels) if gated else nn.Identity()
        nn.init.zeros_(self.norm2.weight)

    def forward(self, x):
        residual = F.gelu(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return x + self.gate(residual)

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels, gated=False):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm_in = nn.BatchNorm2d(out_channels)
        self.conv_res = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm_res = nn.BatchNorm2d(out_channels)
        self.refine = ResidualBlock(out_channels, gated)

    def forward(self, x):
        x = F.max_pool2d(self.conv_in(x), 2)
        x = F.gelu(self.norm_in(x))
        x = F.gelu(x + self.norm_res(self.conv_res(x)))
        return self.refine(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        early_channels, middle_channels, deep_channels = 96, 192, 384
        self.stem = nn.Conv2d(3, 24, kernel_size=2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.stage1 = ConvStage(24, early_channels)
        self.stage2 = ConvStage(early_channels, middle_channels, gated=True)
        self.stage3 = ConvStage(middle_channels, deep_channels, gated=True)
        self.classifier = nn.Linear(4 * middle_channels + 2 * deep_channels, 10)

        self.lateral_projection = nn.Conv2d(
            early_channels + middle_channels, deep_channels, kernel_size=1, bias=False
        )
        self.lateral_norm = nn.BatchNorm2d(deep_channels)
        nn.init.constant_(self.lateral_norm.weight, 0.1)
        self.fusion_refine = ResidualBlock(deep_channels, gated=True)

    @torch.no_grad()
    def fit_stem(self, images):
        patches = images.unfold(1, 2, 4).unfold(2, 2, 4).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        scale = (eigenvalues.clamp_min(0.0) + 0.005).rsqrt()
        filters = (eigenvectors.T * scale[:, None]).reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))
        self.stem.bias.zero_()

    def forward(self, x):
        early = self.stage1(F.gelu(self.stem(x)))
        middle = self.stage2(early)
        deep = self.stage3(middle)

        # Align earlier features with the deep 4x4 grid before mixing them.
        lateral = torch.cat((F.avg_pool2d(early, 4), F.avg_pool2d(middle, 2)), dim=1)
        lateral = self.lateral_norm(self.lateral_projection(lateral))
        deep = self.fusion_refine(deep + lateral)

        coarse = F.avg_pool2d(middle, 4).flatten(1)
        mean = deep.mean(dim=(2, 3))
        peak = deep.amax(dim=(2, 3))
        return self.classifier(torch.cat((0.5 * coarse, mean, peak), dim=1))