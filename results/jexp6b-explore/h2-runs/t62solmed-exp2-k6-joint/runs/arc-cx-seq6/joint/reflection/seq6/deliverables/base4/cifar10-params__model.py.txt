import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pointwise_groups, partial=False):
        super().__init__()
        spatial_channels = in_channels // 2 if partial else in_channels
        self.partial = partial
        self.depthwise = nn.Conv2d(
            spatial_channels,
            spatial_channels,
            3,
            padding=1,
            groups=spatial_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, groups=pointwise_groups, bias=False
        )
        self.norm = nn.BatchNorm2d(out_channels, momentum=0.05)

    def forward(self, x):
        if self.partial:
            spatial, direct = x.chunk(2, dim=1)
            x = torch.cat((self.depthwise(spatial), direct), dim=1)
            # Feed spatially filtered and direct channels to each pointwise group.
            x = torch.channel_shuffle(x, 2)
        else:
            x = self.depthwise(x)
        return F.silu(self.norm(self.pointwise(x)))

class PartialDepthwiseResidual(nn.Module):
    def __init__(self, updated_channels):
        super().__init__()
        self.updated_channels = updated_channels
        self.depthwise = nn.Conv2d(
            updated_channels,
            updated_channels,
            kernel_size=3,
            padding=1,
            groups=updated_channels,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(updated_channels, momentum=0.05)

    def forward(self, x):
        updated = x[:, :self.updated_channels]
        bypass = x[:, self.updated_channels:]
        updated = updated + F.silu(self.norm(self.depthwise(updated)))
        return torch.cat((updated, bypass), dim=1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, 3, padding=1, groups=3, bias=False),
            nn.Conv2d(6, 8, 1, bias=False),
            nn.BatchNorm2d(8, momentum=0.05),
            nn.SiLU(),
        )
        self.features = nn.Sequential(
            SeparableBlock(8, 12, pointwise_groups=2),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(2),
            SeparableBlock(12, 16, pointwise_groups=2),
            nn.ChannelShuffle(2),
            PartialDepthwiseResidual(8),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(4),
            SeparableBlock(16, 20, pointwise_groups=4, partial=True),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(4),
            PartialDepthwiseResidual(4),
            nn.AvgPool2d(kernel_size=(2, 4)),
        )
        self.vertical_weight = nn.Parameter(torch.zeros(20))
        self.classifier = nn.Linear(20, 10)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        halves = self.features(self.stem(x * 4.0 - 2.0))
        upper = halves[:, :, 0, 0]
        lower = halves[:, :, 1, 0]
        pooled = 0.5 * (upper + lower) + self.vertical_weight * (upper - lower)
        return self.classifier(pooled)

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold batch normalization into the evaluated convolutions."""
        self.eval()
        if isinstance(self.stem[2], nn.BatchNorm2d):
            self.stem[1] = fuse_conv_bn_eval(self.stem[1], self.stem[2])
            self.stem[2] = nn.Identity()

        for block in self.features:
            if isinstance(block, SeparableBlock) and isinstance(block.norm, nn.BatchNorm2d):
                block.pointwise = fuse_conv_bn_eval(block.pointwise, block.norm)
                block.norm = nn.Identity()
            elif isinstance(block, PartialDepthwiseResidual) and isinstance(
                block.norm, nn.BatchNorm2d
            ):
                block.depthwise = fuse_conv_bn_eval(block.depthwise, block.norm)
                block.norm = nn.Identity()