"""Compact convolutional classifier with groupwise spatial pooling."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class NormalizedAxialDepthwise(nn.Module):
    """Store the two noncentral taps of each unit-center depthwise filter."""

    def __init__(self, vertical, horizontal):
        super().__init__()
        self.vertical = nn.Parameter(vertical)
        self.horizontal = nn.Parameter(horizontal)

    @staticmethod
    def kernel(taps):
        return torch.cat((taps[:, :1], torch.ones_like(taps[:, :1]), taps[:, 1:]), dim=1)

    def forward(self, x):
        channels = self.vertical.shape[0]
        vertical = self.kernel(self.vertical).reshape(channels, 1, 3, 1)
        horizontal = self.kernel(self.horizontal).reshape(channels, 1, 1, 3)
        x = F.conv2d(x, vertical, padding=(1, 0), groups=channels)
        return F.conv2d(x, horizontal, padding=(0, 1), groups=channels)

class RelativeClassifier(nn.Module):
    """Represent the last class by a zero logit."""

    def __init__(self, weight, bias):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x):
        return F.pad(F.linear(x, self.weight, self.bias), (0, 1))

def axial_depthwise(channels):
    return nn.Sequential(
        nn.Conv2d(
            channels, channels, (3, 1), padding=(1, 0), groups=channels, bias=False
        ),
        nn.Conv2d(
            channels, channels, (1, 3), padding=(0, 1), groups=channels, bias=False
        ),
    )

def separable(in_channels, out_channels, spatial, groups):
    return nn.Sequential(
        spatial,
        nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(3, 9, 3, padding=1, groups=3, bias=False),
                nn.Conv2d(9, 12, 1, bias=False),
                nn.BatchNorm2d(12),
            ),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            separable(12, 12, axial_depthwise(12), groups=3),
            nn.ChannelShuffle(3),
            nn.MaxPool2d(2),
            separable(12, 20, axial_depthwise(12), groups=2),
        )
        self.refine = nn.Sequential(
            axial_depthwise(20),
            nn.Conv2d(20, 20, 1, groups=4, bias=False),
            nn.BatchNorm2d(20),
        )
        self.spatial_weights = nn.Parameter(torch.full((4, 1, 2, 2), 0.25))
        self.classifier = nn.Linear(20, 10)

    def forward(self, x):
        x = self.features(x)
        x = F.silu(x + self.refine(x))
        regions = F.avg_pool2d(x, 4).unflatten(1, (4, 5))
        pooled = (regions * self.spatial_weights).sum(dim=(-2, -1))
        return self.classifier(pooled.flatten(1))

    def fold_batch_norm(self):
        """Materialize the convolution weights and biases used for inference."""
        self.eval()
        for block in (self.features[0], self.features[3], self.features[6], self.refine):
            block[1] = fuse_conv_bn_eval(block[1], block[2])
            block[2] = nn.Identity()

    @torch.no_grad()
    def compress_for_inference(self):
        """Absorb redundant scales and subtract the last class logit."""
        self.fold_batch_norm()
        for block in (self.features[3], self.features[6], self.refine):
            vertical, horizontal = (conv.weight.flatten(1) for conv in block[0])
            vertical_center = vertical[:, 1:2]
            horizontal_center = horizontal[:, 1:2]
            if (vertical_center.abs() < 1e-6).any() or (horizontal_center.abs() < 1e-6).any():
                continue

            block[0] = NormalizedAxialDepthwise(
                vertical[:, ::2] / vertical_center,
                horizontal[:, ::2] / horizontal_center,
            )
            projection = block[1]
            groups = projection.groups
            inputs_per_group = projection.in_channels // groups
            scale = (vertical_center * horizontal_center).reshape(
                groups, 1, inputs_per_group, 1, 1
            )
            projection.weight.view(groups, -1, inputs_per_group, 1, 1).mul_(scale)

        weight = self.classifier.weight
        bias = self.classifier.bias
        self.classifier = RelativeClassifier(weight[:-1] - weight[-1], bias[:-1] - bias[-1])