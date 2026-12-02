"""Wide residual CNN with patch whitening and spatial self-attention."""

import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.pool = nn.MaxPool2d(2)
        self.project_norm = nn.BatchNorm2d(out_channels)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)

    def forward(self, x):
        x = F.gelu(self.project_norm(self.pool(self.project(x))))
        return x + self.residual(x)

class SpatialAttention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.head_width = channels // heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.project = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens)).reshape(
            batch, height * width, 3, self.heads, self.head_width
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        mixed = F.scaled_dot_product_attention(query, key, value)
        mixed = mixed.transpose(1, 2).reshape(batch, height * width, channels)
        tokens = tokens + 0.2 * self.project(mixed)
        return tokens.transpose(1, 2).reshape_as(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 32, kernel_size=2, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stem_norm = nn.BatchNorm2d(32)
        width = 384
        self.stage1 = Stage(32, 96)
        self.stage2 = Stage(96, 192)
        self.stage3 = Stage(192, width)
        self.pool_norm = nn.LayerNorm(2 * width)
        self.classifier = nn.Linear(2 * width, 10)
        self.vertical_classifier = nn.Linear(width, 10, bias=False)
        nn.init.zeros_(self.vertical_classifier.weight)
        self.context = SpatialAttention(192)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12).cpu().double()
        patches -= patches.mean(dim=0, keepdim=True)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T / (values.clamp_min(0) + 0.005).sqrt().unsqueeze(1)
        filters = filters.reshape(12, 3, 2, 2)
        filters = torch.cat((filters, filters[:4].transpose(-1, -2)), dim=0)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = F.gelu(self.stem_norm(self.whiten(x)))
        x = self.stage2(self.stage1(x))
        x = self.stage3(self.context(x))
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        top, bottom = F.adaptive_avg_pool2d(x, (2, 1)).squeeze(-1).unbind(dim=2)
        return self.classifier(self.pool_norm(pooled)) + self.vertical_classifier(top - bottom)