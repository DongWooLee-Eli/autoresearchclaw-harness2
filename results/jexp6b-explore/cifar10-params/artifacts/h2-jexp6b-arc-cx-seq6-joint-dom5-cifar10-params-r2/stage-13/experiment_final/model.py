"""Grouped CIFAR-10 classifier with foldable training branches."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return torch.relu(self.spatial(x) + self.pointwise(x))

    @torch.no_grad()
    def fused(self):
        spatial = fuse_conv_bn_eval(self.spatial[0], self.spatial[1])
        pointwise = fuse_conv_bn_eval(self.pointwise[0], self.pointwise[1])
        spatial.weight[:, :, 1:2, 1:2].add_(pointwise.weight)
        spatial.bias.add_(pointwise.bias)
        return nn.Sequential(spatial, nn.ReLU()).eval()

class CrossConvBlock(nn.Module):
    """A grouped convolution over the center and four axial neighbors."""

    def __init__(self, in_channels, out_channels, groups):
        super().__init__()
        self.vertical = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 1), padding=(1, 0),
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.horizontal = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (1, 3), padding=(0, 1),
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return torch.relu(self.vertical(x) + self.horizontal(x))

    @torch.no_grad()
    def fuse(self):
        vertical = fuse_conv_bn_eval(self.vertical[0], self.vertical[1])
        horizontal = fuse_conv_bn_eval(self.horizontal[0], self.horizontal[1])
        vertical.weight[:, :, 1:2, :].add_(horizontal.weight[:, :, :, 1:2])
        vertical.bias.add_(horizontal.bias)

        # Dilation places the two remaining horizontal taps on either side.
        neighbors = nn.Conv2d(
            horizontal.in_channels, horizontal.out_channels, (1, 2),
            padding=(0, 1), dilation=(1, 2), groups=horizontal.groups, bias=False,
            device=horizontal.weight.device, dtype=horizontal.weight.dtype,
        )
        neighbors.weight[..., 0].copy_(horizontal.weight[..., 0])
        neighbors.weight[..., 1].copy_(horizontal.weight[..., 2])
        self.vertical = vertical
        self.horizontal = neighbors.eval()

class SharedCrossConvBlock(CrossConvBlock):
    """Apply the same grouped filters to both halves of the channels."""

    def __init__(self, in_channels, out_channels, groups):
        super().__init__(in_channels // 2, out_channels // 2, groups // 2)

    def forward(self, x):
        batch, channels, height, width = x.shape
        halves = x.reshape(batch * 2, channels // 2, height, width)
        features = super().forward(halves)
        return features.reshape(batch, 2 * features.size(1), height, width)

class SeparableBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__(
            ConvBlock(in_channels, in_channels, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def fused(self):
        mixer = fuse_conv_bn_eval(self[1], self[2])
        return nn.Sequential(self[0].fused(), mixer, nn.ReLU()).eval()

class RelativeClassifier(nn.Linear):
    """Store the first nine class logits relative to the tenth."""

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear):
        head = cls(
            linear.in_features, linear.out_features - 1,
            device=linear.weight.device, dtype=linear.weight.dtype,
        )
        head.weight.copy_(linear.weight[:-1] - linear.weight[-1:])
        head.bias.copy_(linear.bias[:-1] - linear.bias[-1:])
        return head.eval()

    def forward(self, x):
        return F.pad(super().forward(x), (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 12),
            nn.MaxPool2d(2),
            SharedCrossConvBlock(12, 24, groups=4),
            nn.ChannelShuffle(4),
            nn.MaxPool2d(2),
            SharedCrossConvBlock(24, 32, groups=8),
            nn.ChannelShuffle(8),
            SeparableBlock(32, 40, groups=4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(40, 10)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

    def fuse_for_inference(self):
        self.eval()
        for index, block in enumerate(self.features):
            if isinstance(block, (ConvBlock, SeparableBlock)):
                self.features[index] = block.fused()
            elif isinstance(block, CrossConvBlock):
                block.fuse()
        self.classifier = RelativeClassifier.from_linear(self.classifier)