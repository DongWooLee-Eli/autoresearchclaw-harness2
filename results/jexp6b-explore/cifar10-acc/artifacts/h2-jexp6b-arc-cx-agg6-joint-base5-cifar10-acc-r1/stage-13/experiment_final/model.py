"""Wide residual classifier with adaptive whitening and learned spatial pooling."""

import torch
from torch import nn
from torch.nn import functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // 8)
        self.expand = nn.Linear(channels // 8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        scale = 2 * self.expand(F.gelu(self.reduce(pooled))).sigmoid()
        return x * scale[:, :, None, None]

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels, extra_conv=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.extra = (
            nn.Sequential(
                nn.GELU(),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                ChannelAttention(out_channels),
            )
            if extra_conv
            else nn.Identity()
        )

    def forward(self, x):
        shortcut = F.gelu(self.norm1(F.max_pool2d(self.conv1(x), kernel_size=2)))
        return F.gelu(shortcut + self.extra(self.norm2(self.conv2(shortcut))))

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.heads = 4
        self.head_dim = 32
        width = self.heads * self.head_dim
        self.position = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * width, bias=False)
        self.project = nn.Linear(width, channels, bias=False)
        self.gain = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = (x + self.position(x)).flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens)).reshape(
            batch, height * width, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v)
        context = context.transpose(1, 2).reshape(batch, height * width, -1)
        update = self.project(context) * self.gain.to(context.dtype)
        return x + update.transpose(1, 2).reshape(batch, channels, height, width)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2)
        self.features = nn.Sequential(
            ConvGroup(24, 128),
            ConvGroup(128, 256, extra_conv=True),
            SpatialAttention(256),
            ConvGroup(256, 512, extra_conv=True),
        )
        self.head_norm = nn.LayerNorm(1024)
        self.classifier = nn.Linear(1024, 10, bias=False)
        self.pool_score = nn.Conv2d(512, 4, 1, bias=False)
        nn.init.zeros_(self.pool_score.weight)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        scale = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
        filters = eigenvectors.T * scale[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        features = self.features(F.gelu(self.whiten(x)))
        weights = self.pool_score(features).flatten(2).float().softmax(dim=-1)
        grouped = features.flatten(2).unflatten(1, (4, 128))
        pooled = (grouped * weights.to(grouped.dtype).unsqueeze(2)).sum(dim=-1)
        pooled = torch.cat((features.amax(dim=(2, 3)), pooled.flatten(1)), dim=1)
        return self.classifier(self.head_norm(pooled))