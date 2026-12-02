"""A compact CNN with a coarse spatial readout."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

def separable(in_channels, out_channels, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, (3, 1), padding=(1, 0), bias=False),
            nn.Conv2d(8, 12, (1, 3), padding=(0, 1), groups=4, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
        )
        self.block1 = separable(12, 16, groups=2)
        self.block2 = separable(16, 24, groups=4)
        self.refine = nn.Sequential(
            # Sample the four corners of a 3x3 neighborhood. The skip carries the center.
            nn.Conv2d(24, 24, 2, padding=1, dilation=2, groups=24, bias=False),
            nn.BatchNorm2d(24),
        )
        self.head = nn.Linear(4 * 2 + 20, 10)

    def fold_batch_norm(self):
        """Permanently fold batch normalization into convolutions for inference."""
        self.train(False)
        stages = ((self.stem, 2), (self.block1, 2), (self.block2, 2), (self.refine, 1))
        for stage, bn_index in stages:
            stage[bn_index - 1] = fuse_conv_bn_eval(stage[bn_index - 1], stage[bn_index])
            del stage[bn_index]

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 2)
        x = F.max_pool2d(F.silu(self.block1(x)), 2)
        x = torch.channel_shuffle(x, 2)
        x = F.silu(self.block2(x))
        x = F.silu(x + self.refine(x))
        spatial = F.adaptive_avg_pool2d(x[:, :4], (2, 1)).flatten(1)
        pooled = x[:, 4:].mean(dim=(2, 3))
        return self.head(torch.cat((spatial, pooled), dim=1))