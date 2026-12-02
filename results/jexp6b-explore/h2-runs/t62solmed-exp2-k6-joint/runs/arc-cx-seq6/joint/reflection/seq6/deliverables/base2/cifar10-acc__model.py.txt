"""Residual CNN with patch whitening, channel attention, and spatial readouts."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 8
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, features):
        summary = features.mean(dim=(2, 3))
        gate = 2.0 * self.expand(F.gelu(self.reduce(summary))).sigmoid()
        return features * gate[:, :, None, None]

class ResidualBlock(nn.Module):
    def __init__(self, channels, attention=False):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.1)
        self.attention = ChannelAttention(channels) if attention else nn.Identity()

    def forward(self, features):
        return F.gelu(features + self.attention(self.branch(features)))

def conv_stage(in_channels, out_channels, depth, attention=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        *(
            ResidualBlock(out_channels, attention=attention and block == depth - 1)
            for block in range(depth)
        ),
    )

class CNN(nn.Module):
    def __init__(self, whitening_weight):
        super().__init__()
        self.register_buffer("whitening_weight", whitening_weight)
        self.whitening_bias = nn.Parameter(torch.zeros(whitening_weight.shape[0]))
        self.high_resolution = conv_stage(24, 96, depth=2)
        self.mid_resolution = conv_stage(96, 192, depth=3, attention=True)
        self.low_resolution = conv_stage(192, 384, depth=2, attention=True)
        self.peak_logit = nn.Parameter(torch.zeros(384))
        self.dropout = nn.Dropout(0.10)
        self.classifier = nn.Linear(192 + 384, 10)
        self.spatial_classifier = nn.Linear(384 * 4, 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)

    def forward(self, images):
        images = F.pad(images, (0, 1, 0, 1), mode="reflect")
        features = F.conv2d(images, self.whitening_weight, self.whitening_bias)
        mid = self.mid_resolution(self.high_resolution(F.gelu(features)))
        low = self.low_resolution(mid)

        mid_mean = mid.mean(dim=(2, 3))
        low_mean = low.mean(dim=(2, 3))
        low_peak = low.amax(dim=(2, 3))
        peak_weight = self.peak_logit.sigmoid().to(low_mean.dtype)
        low_pooled = low_mean.lerp(low_peak, peak_weight)
        pooled = torch.cat((mid_mean, low_pooled), dim=1)

        quadrants = F.avg_pool2d(low, kernel_size=2)
        centered = quadrants - low_mean[:, :, None, None]
        spatial_logits = self.spatial_classifier(self.dropout(centered.flatten(1)))
        return self.classifier(self.dropout(pooled)) + 0.25 * spatial_logits