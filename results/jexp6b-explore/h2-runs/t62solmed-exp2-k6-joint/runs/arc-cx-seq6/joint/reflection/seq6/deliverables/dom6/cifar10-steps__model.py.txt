"""Compact convolutional classifier with a fixed multiscale patch transform."""

import torch
import torch.nn.functional as F
from torch import nn

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels, momentum=0.1),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.1),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.down(x)
        return self.activation(self.refine(x) + x)

class CNN(nn.Module):
    def __init__(self, patch_filters):
        super().__init__()
        self.register_buffer("patch_filters", patch_filters)
        self.stem = Stage(patch_filters.size(0), 48)
        self.mid = Stage(48, 96)
        self.deep = Stage(96, 128)
        self.mid_norm = nn.LayerNorm(96 * 2)
        self.deep_norm = nn.LayerNorm(128 * 5)
        self.classifier = nn.Linear(96 * 2 + 128 * 5, 10)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.patch_filters, padding=1))
        mid = self.mid(self.stem(x))
        deep = self.deep(mid)

        # Preserve local texture responses and coarse object layout.
        mid_summary = torch.cat((mid.mean(dim=(2, 3)), mid.amax(dim=(2, 3))), dim=1)
        deep_layout = F.adaptive_avg_pool2d(deep, 2).flatten(1)
        deep_summary = torch.cat((deep_layout, deep.amax(dim=(2, 3))), dim=1)
        features = torch.cat((self.mid_norm(mid_summary), self.deep_norm(deep_summary)), dim=1)
        return self.classifier(features)