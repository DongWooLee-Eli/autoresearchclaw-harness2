"""Compact CIFAR-10 classifier with local context and a quadrant readout."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                padding=padding, groups=groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def fold_batch_norm(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        self[1] = nn.Identity()

def separable_block(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, (1, 3), padding=(0, 1),
            groups=in_channels, bias=False,
        ),
        ConvAct(in_channels, in_channels, (3, 1), padding=(1, 0), groups=in_channels),
        ConvAct(in_channels, out_channels, 1, groups=pointwise_groups),
        nn.ChannelShuffle(pointwise_groups),
        nn.MaxPool2d(2),
    )

class ContextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = ConvAct(32, 20, 1, groups=4)

    def forward(self, x):
        context = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        # Give each group the local and averaged features for the same input channels.
        features = torch.stack((x, context), dim=2).flatten(1, 2)
        return F.max_pool2d(self.project(features), 2)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvAct(3, 4, (1, 3), padding=(0, 1)),
            ConvAct(4, 10, (3, 1), padding=(1, 0)),
            separable_block(10, 12),
            separable_block(12, 16, pointwise_groups=2),
            ContextBlock(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.global_logits = nn.Linear(20, 10)
        self.spatial_projection = nn.Linear(20, 3, bias=False)
        self.spatial_logits = nn.Linear(9, 10, bias=False)

    def forward(self, x):
        quadrants = self.features(x).flatten(2).transpose(1, 2)
        pooled = quadrants.mean(dim=1)
        deviations = quadrants[:, :3] - pooled.unsqueeze(1)
        spatial = self.spatial_projection(deviations).flatten(1)
        return self.global_logits(pooled) + self.spatial_logits(spatial)

    def prepare_for_inference(self):
        self.train(False)
        for layer in self.features.modules():
            if isinstance(layer, ConvAct):
                layer.fold_batch_norm()