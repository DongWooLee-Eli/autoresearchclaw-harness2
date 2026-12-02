"""Residual convolutional classifier for 32-by-32 images."""
import torch
import torch.nn.functional as F
from torch import nn

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            conv_bn(channels, channels),
            nn.GELU(),
            conv_bn(channels, channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.1)
        self.channel_gate = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.GELU(),
            nn.Linear(channels // 4, channels),
        )
        nn.init.zeros_(self.channel_gate[-1].weight)
        nn.init.zeros_(self.channel_gate[-1].bias)
        self.activation = nn.GELU()

    def forward(self, x):
        residual = self.residual(x)
        gates = 2 * self.channel_gate(residual.mean(dim=(2, 3))).sigmoid()
        return self.activation(x + residual * gates[:, :, None, None])

def stage(in_channels, out_channels, depth):
    return nn.Sequential(
        conv_bn(in_channels, out_channels),
        nn.MaxPool2d(2),
        nn.GELU(),
        *(ResidualBlock(out_channels) for _ in range(depth)),
    )

def spatial_summary(x, pool_size):
    regions = F.avg_pool2d(x, kernel_size=pool_size).flatten(1)
    return torch.cat((regions, x.amax(dim=(2, 3))), dim=1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2, bias=False)
        self.whitening.requires_grad_(False)
        self.stem = nn.Sequential(
            conv_bn(24, 48),
            nn.GELU(),
            stage(48, 96, depth=2),
        )
        self.middle = stage(96, 192, depth=3)
        self.final = stage(192, 384, depth=3)
        self.token_norm = nn.LayerNorm(384)
        self.position = nn.Parameter(torch.zeros(1, 16, 384))
        self.attention = nn.MultiheadAttention(384, 6, batch_first=True)
        self.attention_scale = nn.Parameter(torch.full((384,), 0.1))
        self.middle_projection = nn.Sequential(
            nn.Linear(5 * 192, 384, bias=False),
            nn.LayerNorm(384),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(6 * 384, 100),
        )

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Sample patches across every normalized training image.
        patches = F.unfold(images, kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches.sub_(patches.mean(dim=0))
        covariance = patches.T @ patches / patches.size(0)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)
        self.whitening.weight.copy_(filters)

    def forward(self, x):
        x = F.gelu(self.whitening(F.pad(x, (0, 1, 0, 1), mode="replicate")))
        middle = self.middle(self.stem(x))
        final = self.final(middle)
        tokens = final.flatten(2).transpose(1, 2)
        normalized = self.token_norm(tokens) + self.position.to(tokens.dtype)
        context, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + context * self.attention_scale.to(context.dtype)
        final = tokens.transpose(1, 2).reshape_as(final)
        detail = self.middle_projection(spatial_summary(middle, pool_size=4))
        pooled = torch.cat((spatial_summary(final, pool_size=2), detail), dim=1)
        return self.classifier(pooled)