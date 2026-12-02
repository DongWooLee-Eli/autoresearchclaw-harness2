"""Grouped depthwise classifier with 1,397 elements after inference fusion."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, groups=1):
        height, width = kernel_size
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=(height // 2, width // 2),
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def fused_conv(self):
        return fuse_conv_bn_eval(self[0], self[1])

class DirectionalConv(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__()
        self.square = ConvNorm(in_channels, out_channels, (3, 3), groups)
        self.horizontal = ConvNorm(in_channels, out_channels, (1, 3), groups)
        self.vertical = ConvNorm(in_channels, out_channels, (3, 1), groups)
        nn.init.constant_(self.horizontal[1].weight, 0.5)
        nn.init.constant_(self.vertical[1].weight, 0.5)

    def forward(self, x):
        return self.square(x) + self.horizontal(x) + self.vertical(x)

    @torch.no_grad()
    def fused_conv(self):
        square = self.square.fused_conv()
        horizontal = self.horizontal.fused_conv()
        vertical = self.vertical.fused_conv()
        square.weight.add_(F.pad(horizontal.weight, (0, 0, 1, 1)))
        square.weight.add_(F.pad(vertical.weight, (1, 1, 0, 0)))
        square.bias.add_(horizontal.bias + vertical.bias)
        return square

class AxialDepthwise(nn.Module):
    """Store five spatial coefficients and one bias per channel after fusion."""

    def __init__(self, channels):
        super().__init__()
        self.horizontal = ConvNorm(channels, channels, (1, 3), groups=channels)
        self.vertical = ConvNorm(channels, channels, (3, 1), groups=channels)
        nn.init.constant_(self.horizontal[1].weight, 0.7071)
        nn.init.constant_(self.vertical[1].weight, 0.7071)

    def forward(self, x):
        return self.horizontal(x) + self.vertical(x)

    @torch.no_grad()
    def fused_conv(self):
        horizontal = self.horizontal.fused_conv()
        vertical = self.vertical.fused_conv()
        horizontal.weight[:, :, :, 1:2].add_(vertical.weight[:, :, 1:2, :])
        horizontal.bias.add_(vertical.bias)

        # Two dilated taps cover the rows above and below the center.
        vertical.weight = nn.Parameter(
            vertical.weight[:, :, ::2, :].contiguous(), requires_grad=False
        )
        vertical.kernel_size = (2, 1)
        vertical.dilation = (2, 1)
        vertical.bias = None
        self.horizontal = horizontal
        self.vertical = vertical
        return self

class SpatialBlock(nn.Module):
    def __init__(self, spatial, in_channels, out_channels, mix_groups=1, shuffle=False):
        super().__init__()
        self.residual = in_channels == out_channels
        self.spatial = spatial
        self.shuffle = nn.ChannelShuffle(mix_groups) if shuffle else nn.Identity()
        self.mix = ConvNorm(in_channels, out_channels, (1, 1), groups=mix_groups)
        self.activation = nn.SiLU()

    def forward(self, x):
        spatial = self.activation(self.spatial(x))
        features = self.mix(self.shuffle(spatial))
        if self.residual:
            features = features + x
        return self.activation(features)

    def fold_batch_norm(self):
        self.spatial = self.spatial.fused_conv()
        self.mix = self.mix.fused_conv()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = DirectionalConv(3, 8)
        self.features = nn.Sequential(
            nn.SiLU(),
            nn.MaxPool2d(2),
            SpatialBlock(AxialDepthwise(8), 8, 16),
            SpatialBlock(AxialDepthwise(16), 16, 16, mix_groups=4, shuffle=True),
            nn.MaxPool2d(2),
            SpatialBlock(
                DirectionalConv(16, 16, groups=16), 16, 20,
                mix_groups=2, shuffle=True,
            ),
            SpatialBlock(AxialDepthwise(20), 20, 20, mix_groups=4),
        )
        self.vertical_pool = nn.AvgPool2d((4, 8))
        self.classifier = nn.Linear(24, 10)

    def forward(self, x):
        halves = self.vertical_pool(self.features(self.stem(x))).squeeze(-1)
        global_mean = halves.mean(dim=2)
        contrast = halves[:, :, 0] - halves[:, :, 1]
        group_contrast = contrast.reshape(-1, 4, 5).mean(dim=2)
        return self.classifier(torch.cat((global_mean, group_contrast), dim=1))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.stem = self.stem.fused_conv()
        for stage in self.features:
            if isinstance(stage, SpatialBlock):
                stage.fold_batch_norm()

        # Express each logit relative to the last class, whose logit is zero.
        weight = self.classifier.weight
        bias = self.classifier.bias
        relative = nn.Linear(
            self.classifier.in_features, self.classifier.out_features - 1,
            device=weight.device, dtype=weight.dtype,
        )
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = nn.Sequential(relative, nn.ConstantPad1d((0, 1), 0.0))