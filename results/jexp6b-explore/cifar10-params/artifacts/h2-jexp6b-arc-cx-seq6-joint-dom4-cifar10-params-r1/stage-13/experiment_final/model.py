"""Compact convolutional classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SharedDepthwise(nn.Sequential):
    def __init__(self, filters):
        super().__init__(
            nn.Conv2d(filters, filters, 3, padding=1, groups=filters, bias=False),
            nn.BatchNorm2d(filters),
            nn.SiLU(inplace=True),
        )
        self.filters = filters

    def forward(self, x):
        # Fold channel groups into the batch to reuse the same spatial filters.
        height, width = x.shape[-2:]
        groups = x.reshape(-1, self.filters, height, width)
        return super().forward(groups).reshape_as(x)

def separable(in_channels, out_channels):
    return nn.Sequential(
        SharedDepthwise(in_channels // 2),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class FeatureExpansion(nn.Module):
    def __init__(self, channels, added_channels, carried_channels):
        super().__init__()
        self.carried_channels = carried_channels
        self.new_features = separable(channels, added_channels)

    def forward(self, x):
        return torch.cat((x[:, :self.carried_channels], self.new_features(x)), dim=1)

class ResidualDepthwise(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.filter = SharedDepthwise(filters)

    def forward(self, x):
        return x + self.filter(x)

class SpatialClassifier(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.project = nn.Conv2d(channels, classes, 1, bias=False)
        self.spatial_weights = nn.Parameter(torch.full((classes, 2, 2), 0.25))
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward(self, x):
        class_maps = self.project(x)
        return (class_maps * self.spatial_weights).sum(dim=(-2, -1)) + self.bias

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False),
            nn.BatchNorm2d(6),
            nn.Conv2d(6, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(inplace=True),
            separable(12, 14),
            nn.MaxPool2d(2),
            FeatureExpansion(14, added_channels=6, carried_channels=10),
            nn.MaxPool2d(2),
            FeatureExpansion(16, added_channels=8, carried_channels=16),
            nn.MaxPool2d(2),
            ResidualDepthwise(filters=6),
            nn.AvgPool2d(2),
            SpatialClassifier(24, 10),
        )

    def forward(self, x):
        return self.net(x)

    def fuse_for_inference(self):
        self.train(False)
        for block in list(self.modules()):
            if isinstance(block, nn.Sequential):
                for index in range(1, len(block)):
                    if isinstance(block[index], nn.BatchNorm2d):
                        block[index - 1] = fuse_conv_bn_eval(
                            block[index - 1], block[index],
                        )
                        block[index] = nn.Identity()