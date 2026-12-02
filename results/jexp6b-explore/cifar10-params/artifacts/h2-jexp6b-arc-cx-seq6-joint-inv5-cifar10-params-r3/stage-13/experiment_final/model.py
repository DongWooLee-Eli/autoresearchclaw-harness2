"""Compact convolutional classifier for CIFAR-10."""
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, kernel_size, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, groups=groups, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class CrossStem(nn.Module):
    """Mix RGB over a five-tap cross at each pixel."""

    def __init__(self):
        super().__init__()
        self.horizontal = nn.Conv2d(3, 12, (1, 3), padding=(0, 1), bias=False)
        self.vertical = nn.Conv2d(
            3, 12, (2, 1), padding=(1, 0), dilation=(2, 1), bias=False,
        )
        self.norm = nn.BatchNorm2d(12)
        self.activation = nn.SiLU()

    @torch.no_grad()
    def fold_batch_norm(self):
        scale = self.norm.weight * (self.norm.running_var + self.norm.eps).rsqrt()
        self.horizontal = fuse_conv_bn_eval(self.horizontal, self.norm)
        self.vertical.weight.mul_(scale.view(-1, 1, 1, 1))
        self.norm = nn.Identity()

    def forward(self, x):
        return self.activation(self.norm(self.horizontal(x) + self.vertical(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = CrossStem()
        self.features = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=False),
            conv_block(12, 12, 1),
            nn.MaxPool2d(2),
            conv_block(12, 12, 3, groups=12),
            conv_block(12, 16, 1),
            conv_block(16, 16, 3, groups=16),
            conv_block(16, 20, 1, groups=4),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.classifier = nn.Linear(20, 10)
        self.vertical_weight = nn.Parameter(torch.zeros(10))

    def fold_batch_norm(self):
        self.eval()
        self.stem.fold_batch_norm()
        for index, stage in enumerate(self.features):
            if isinstance(stage, nn.Sequential):
                conv, norm, activation = stage
                self.features[index] = nn.Sequential(
                    fuse_conv_bn_eval(conv, norm), activation,
                ).eval()

    def forward(self, x):
        bands = self.features(self.stem(x)).squeeze(-1).transpose(1, 2)
        top, bottom = self.classifier(bands).unbind(dim=1)
        return 0.5 * (top + bottom) + self.vertical_weight * (top - bottom)