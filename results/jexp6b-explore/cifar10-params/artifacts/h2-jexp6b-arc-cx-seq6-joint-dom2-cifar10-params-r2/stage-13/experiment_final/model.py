"""Grouped CIFAR-10 CNN with a five-tap kernel in the final convolutional block."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, 3, padding=1, groups=groups, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class CrossBlock(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.horizontal = nn.Conv2d(
            channels, channels, (1, 3), padding=(0, 1), groups=groups, bias=False
        )
        # The two vertical taps sit immediately above and below the center.
        self.vertical = nn.Conv2d(
            channels,
            channels,
            (2, 1),
            padding=(1, 0),
            dilation=(2, 1),
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return F.silu(self.norm(self.horizontal(x) + self.vertical(x)))

    @torch.no_grad()
    def fuse_for_inference(self):
        scale = self.norm.weight * torch.rsqrt(self.norm.running_var + self.norm.eps)
        # Both branches absorb the gain. The horizontal branch also absorbs the offset.
        self.horizontal = fuse_conv_bn_eval(self.horizontal, self.norm)
        self.vertical.weight.mul_(scale[:, None, None, None])
        self.norm = nn.Identity()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_block(3, 8)
        self.middle = conv_block(8, 12, groups=2)
        self.deep = CrossBlock(12, groups=4)
        self.head = nn.Linear(12 + 2 * 12, 10)

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 2)
        middle = F.max_pool2d(self.middle(x), 2)
        deep = self.deep(F.channel_shuffle(middle, 2))

        global_features = middle.mean(dim=(2, 3))
        vertical_features = F.avg_pool2d(deep, (4, 8)).flatten(1)
        logits = self.head(torch.cat((global_features, vertical_features), dim=1))
        if self.head.out_features == 9:
            logits = F.pad(logits, (1, 0))
        return logits

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold normalization and express each class score relative to class zero."""
        self.eval()
        for block in (self.stem, self.middle):
            block[0] = fuse_conv_bn_eval(block[0], block[1])
            block[1] = nn.Identity()
        self.deep.fuse_for_inference()

        head = self.head
        reference_head = nn.Linear(
            head.in_features,
            head.out_features - 1,
            device=head.weight.device,
            dtype=head.weight.dtype,
        )
        reference_head.weight.copy_(head.weight[1:] - head.weight[:1])
        reference_head.bias.copy_(head.bias[1:] - head.bias[:1])
        self.head = reference_head.eval()