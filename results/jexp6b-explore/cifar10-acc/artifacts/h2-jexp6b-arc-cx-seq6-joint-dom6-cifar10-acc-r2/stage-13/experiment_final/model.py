"""Multiscale residual CNN with a training-split whitening stem."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn(in_channels, out_channels, kernel_size, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

@torch.no_grad()
def whitening_filters(images):
    # Use disjoint 2-by-2 patches from up to 1,024 normalized training images.
    patches = F.unfold(images[:1024], kernel_size=2, stride=2)
    patches = patches.transpose(0, 1).reshape(12, -1)
    patches = patches - patches.mean(dim=1, keepdim=True)
    covariance = patches @ patches.T / patches.shape[1]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    scales = (eigenvalues.clamp_min(0) + 0.05).rsqrt()
    filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0).contiguous()

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = (
            conv_bn(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )
        self.branch = nn.Sequential(
            conv_bn(in_channels, out_channels, 3),
            nn.SiLU(),
            conv_bn(out_channels, out_channels, 3),
        )

    def forward(self, x):
        return F.silu(self.projection(x) + self.branch(x))

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2, ceil_mode=True)
        self.spatial = conv_bn(channels, channels, 3, stride=2)
        nn.init.constant_(self.spatial[1].weight, 0.1)

    def forward(self, x):
        return self.pool(x) + self.spatial(x)

class CovarianceHead(nn.Module):
    def __init__(self, in_channels, width=24):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, width, 1, bias=False)
        row, col = torch.triu_indices(width, width)
        self.register_buffer("row", row, persistent=False)
        self.register_buffer("col", col, persistent=False)
        features = width * (width + 1) // 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.2),
            nn.Linear(features, 10, bias=False),
        )
        nn.init.zeros_(self.classifier[-1].weight)

    def forward(self, feature_map):
        tokens = self.projection(feature_map).flatten(2).float()
        centered = tokens - tokens.mean(dim=2, keepdim=True)
        covariance = (centered @ centered.transpose(1, 2)).float() / centered.size(2)
        return self.classifier(covariance[:, self.row, self.col])

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.whitening = nn.Parameter(filters)
        self.features = nn.Sequential(
            conv_bn(24, 96, 3),
            nn.SiLU(),
            Downsample(96),
            ResidualBlock(96, 128),
            ResidualBlock(128, 128),
        )
        self.middle = nn.Sequential(
            Downsample(128),
            ResidualBlock(128, 256),
            ResidualBlock(256, 256),
        )
        self.deep = nn.Sequential(
            Downsample(256),
            ResidualBlock(256, 384),
            ResidualBlock(384, 384),
        )
        self.spatial_attention = nn.Conv2d(384, 4, 1, bias=False)
        nn.init.zeros_(self.spatial_attention.weight)
        feature_count = 128 + 256 + 3 * 384
        self.head = nn.Sequential(
            nn.LayerNorm(feature_count),
            nn.Dropout(0.15),
            nn.Linear(feature_count, 10),
        )

        self.middle_covariance = CovarianceHead(256)
        self.deep_covariance = CovarianceHead(384)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening))
        fine = self.features(x)
        middle = self.middle(fine)
        deep = self.deep(middle)
        weights = self.spatial_attention(deep).flatten(2).float().softmax(dim=-1)
        groups = deep.flatten(2).reshape(deep.size(0), 4, 96, -1)
        attended = (groups * weights.unsqueeze(2).to(deep.dtype)).sum(dim=-1).flatten(1)
        pooled = torch.cat((
            fine.mean(dim=(2, 3)),
            middle.mean(dim=(2, 3)),
            deep.mean(dim=(2, 3)),
            deep.amax(dim=(2, 3)),
            attended,
        ), dim=1)
        covariance_logits = self.middle_covariance(middle) + self.deep_covariance(deep)
        return self.head(pooled) + 0.25 * covariance_logits