"""Residual convolutional classifier with a cosine readout."""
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
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.residual(x))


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
        # Refine the 8-by-8 feature map before reducing it to 4 by 4.
        self.final = nn.Sequential(
            conv_bn(192, 384),
            nn.GELU(),
            ResidualBlock(384),
            ResidualBlock(384),
            nn.MaxPool2d(2),
            ResidualBlock(384),
        )
        self.middle_projection = nn.Sequential(
            nn.Linear(5 * 192, 384, bias=False),
            nn.LayerNorm(384),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.1)
        self.class_weights = nn.Parameter(torch.empty(100, 6 * 384))
        nn.init.normal_(self.class_weights, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(2.89))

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
        detail = self.middle_projection(spatial_summary(middle, pool_size=4))
        global_features = F.normalize(spatial_summary(final, pool_size=2).float(), dim=1)
        detail = F.normalize(detail.float(), dim=1)
        pooled = self.dropout(torch.cat((global_features, 0.5 * detail), dim=1))
        weights = F.normalize(self.class_weights, dim=1)
        similarity = F.linear(F.normalize(pooled, dim=1), weights)
        return similarity.float() * self.logit_scale.exp().clamp(max=40.0)
