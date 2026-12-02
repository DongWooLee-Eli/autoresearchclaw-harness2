"""Compact spatial classifier for CIFAR-10."""

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SharedDepthwise(nn.Module):
    """Apply the same spatial filter bank to both halves of the channels."""

    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.filters = nn.Conv2d(half, half, 3, padding=1, groups=half, bias=False)

    def forward(self, x):
        first, second = x.chunk(2, dim=1)
        return torch.cat((self.filters(first), self.filters(second)), dim=1)

def separable(in_channels, out_channels, pointwise_groups, share_spatial=False):
    if share_spatial:
        spatial = SharedDepthwise(in_channels)
    else:
        spatial = nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        )
    return nn.Sequential(
        spatial,
        nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            # Learn a color mixture and a full spatial filter for each channel.
            nn.Conv2d(3, 16, 1, bias=False),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.stage1 = nn.Sequential(
            separable(16, 24, pointwise_groups=4, share_spatial=True),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.stage2 = nn.Sequential(
            nn.ChannelShuffle(4),
            separable(24, 32, pointwise_groups=8, share_spatial=True),
            nn.SiLU(),
        )
        self.refine = separable(32, 32, pointwise_groups=8, share_spatial=True)
        self.activation = nn.SiLU()
        self.head = nn.Sequential(
            # Keep upper and lower image features separate.
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Conv2d(32, 8, 1, groups=4, bias=False),
            nn.Flatten(),
            nn.Linear(8 * 2, 10),
        )

    def forward(self, x):
        x = self.stage2(self.stage1(self.stem(x)))
        x = self.activation(x + self.refine(x))
        return self.head(x)

    def fuse_for_inference(self):
        self.eval()
        for block in (self.stem, self.stage1[0], self.stage2[1], self.refine):
            for i, layer in enumerate(block):
                if isinstance(layer, nn.BatchNorm2d):
                    block[i - 1] = fuse_conv_bn_eval(block[i - 1], layer)
                    block[i] = nn.Identity()