"""Compact CIFAR-10 classifier with depthwise scale folding."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, *, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def fuse_for_inference(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        del self[1]

class UnitDepthwise(nn.Module):
    """Store each unit filter in stereographic coordinates."""

    def __init__(self, coordinates, kernel_size, padding):
        super().__init__()
        self.coordinates = nn.Parameter(coordinates, requires_grad=False)
        self.kernel_size = kernel_size
        self.padding = padding

    @classmethod
    def from_conv(cls, conv):
        taps = conv.weight.flatten(1)
        magnitude = taps.norm(dim=1, keepdim=True)
        last = taps[:, -1:]
        # Choose the sign so the represented direction lies in the upper hemisphere.
        signed_magnitude = torch.where(last < 0, -magnitude, magnitude)
        denominator = magnitude + last.abs()
        denominator = torch.where(denominator > 0, denominator, 1.0)
        coordinates = taps[:, :-1] / denominator
        coordinates = torch.where(last < 0, -coordinates, coordinates)
        return cls(coordinates, conv.kernel_size, conv.padding), signed_magnitude[:, 0]

    def forward(self, features):
        squared_radius = self.coordinates.square().sum(dim=1, keepdim=True)
        denominator = 1.0 + squared_radius
        taps = torch.cat(
            (
                2.0 * self.coordinates / denominator,
                (1.0 - squared_radius) / denominator,
            ),
            dim=1,
        )

        pad_h, pad_w = self.padding
        padded = F.pad(features, (pad_w, pad_w, pad_h, pad_h))
        height, width = features.shape[-2:]
        kernel_h, kernel_w = self.kernel_size
        taps = taps.unbind(dim=1)
        output = padded[:, :, :height, :width] * taps[0][None, :, None, None]
        for index in range(1, kernel_h * kernel_w):
            row, col = divmod(index, kernel_w)
            shifted = padded[:, :, row:row + height, col:col + width]
            output.addcmul_(shifted, taps[index][None, :, None, None])
        return output

class SeparableConv(nn.Sequential):
    def __init__(
        self, in_channels, out_channels, *, pointwise_groups=1, factor_spatial=False
    ):
        if factor_spatial:
            vertical = nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=in_channels,
                bias=False,
            )
            horizontal = nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=(1, 3),
                padding=(0, 1),
                groups=in_channels,
                bias=False,
            )
            nn.init.dirac_(vertical.weight, groups=in_channels)
            spatial_layers = (vertical, horizontal)
        else:
            spatial_layers = (
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    padding=1,
                    groups=in_channels,
                    bias=False,
                ),
            )

        super().__init__(
            *spatial_layers,
            ConvNorm(in_channels, out_channels, 1, groups=pointwise_groups),
        )

    def fold_spatial_scales(self):
        pointwise = self[-1][0]
        groups = pointwise.groups
        weights = pointwise.weight.unflatten(
            0, (groups, pointwise.out_channels // groups)
        )
        for index in range(len(self) - 1):
            spatial, scales = UnitDepthwise.from_conv(self[index])
            self[index] = spatial.eval()
            weights.mul_(scales.reshape(groups, 1, -1, 1, 1))

class RelativeClassifier(nn.Module):
    """Store nine logit differences relative to the final class."""

    def __init__(self, classifier):
        super().__init__()
        weight = classifier.weight
        bias = classifier.bias
        self.weight = nn.Parameter(weight[:-1] - weight[-1], requires_grad=False)
        self.bias = nn.Parameter(bias[:-1] - bias[-1], requires_grad=False)

    def forward(self, features):
        return F.pad(F.linear(features, self.weight, self.bias), (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvNorm(3, 12, 3),
            nn.SiLU(),
            SeparableConv(12, 16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            SeparableConv(16, 24, pointwise_groups=2),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(2),
            SeparableConv(24, 32, pointwise_groups=4, factor_spatial=True),
            nn.SiLU(),
        )
        self.refine = SeparableConv(32, 32, pointwise_groups=8, factor_spatial=True)
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(32, 10)

    def forward(self, images):
        features = self.features(images)
        features = self.activation(features + self.refine(features))
        return self.classifier(self.pool(features).flatten(1))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, SeparableConv):
                module.fold_spatial_scales()
            if isinstance(module, ConvNorm):
                module.fuse_for_inference()
        self.classifier = RelativeClassifier(self.classifier).eval()