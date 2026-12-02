"""Compact CIFAR-10 classifier with a vertically pooled readout."""
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def fold_conv_bn(layers, conv_index):
    norm_index = conv_index + 1
    layers[conv_index] = fuse_conv_bn_eval(layers[conv_index], layers[norm_index])
    layers[norm_index] = nn.Identity()

class ResidualSeparable(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.extra_channels = out_channels - in_channels
        self.branch = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        shortcut = F.pad(x, (0, 0, 0, 0, 0, self.extra_channels)) if self.extra_channels else x
        return shortcut + self.branch(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 10, 1, bias=False),
            nn.Conv2d(10, 10, 3, padding=1, groups=10, bias=False),
            nn.BatchNorm2d(10),
            nn.SiLU(inplace=True),
            ResidualSeparable(10, 14),
            nn.MaxPool2d(2),
            ResidualSeparable(14, 16),
            nn.MaxPool2d(2),
            ResidualSeparable(16, 16),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(16 * 2, 10)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))

    def fold_batch_norm(self):
        self.eval()
        fold_conv_bn(self.features, 1)
        for block in self.features:
            if isinstance(block, ResidualSeparable):
                fold_conv_bn(block.branch, 1)