"""Compact convolutional classifier with depthwise spatial filtering."""

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

def separable_block(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False,
        ),
        nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(3, 8, 2, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(inplace=True),
            ),
            separable_block(8, 12),
            nn.MaxPool2d(2),
            separable_block(12, 16),
            nn.MaxPool2d(2),
        )
        self.refine = separable_block(16, 16, pointwise_groups=4)
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(16 * 2, 10)

    def forward(self, x):
        # Keep the spatial size for two successive stride-two pools.
        x = self.encoder(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = x + self.refine(x)
        return self.classifier(self.pool(x).flatten(1))

    def fuse_for_inference(self):
        self.eval()
        for block in (*self.encoder, self.refine):
            if isinstance(block, nn.Sequential) and isinstance(block[-2], nn.BatchNorm2d):
                block[-3] = fuse_conv_bn_eval(block[-3], block[-2])
                block[-2] = nn.Identity()