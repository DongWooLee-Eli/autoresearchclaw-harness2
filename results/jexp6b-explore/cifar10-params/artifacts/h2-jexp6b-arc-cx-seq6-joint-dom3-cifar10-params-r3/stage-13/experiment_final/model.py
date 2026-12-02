"""Compact convolutional classifier for CIFAR-10."""

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, pointwise_groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 9, 3, padding=1, groups=3, bias=False),
            nn.BatchNorm2d(9),
            nn.SiLU(),
            nn.Conv2d(9, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            SeparableConv(12, 12),
            nn.MaxPool2d(2),
            SeparableConv(12, 16, pointwise_groups=2),
            nn.MaxPool2d(2),
            SeparableConv(16, 14),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(14, 10),
        )

    @property
    def penultimate_block(self):
        return self.features[-3]

    def forward(self, x):
        return self.classifier(self.features(x))

    def fold_batch_norm(self):
        self.eval()
        self.features[0] = fuse_conv_bn_eval(self.features[0], self.features[1])
        self.features[1] = nn.Identity()
        self.features[3] = fuse_conv_bn_eval(self.features[3], self.features[4])
        self.features[4] = nn.Identity()
        for block in self.features:
            if isinstance(block, SeparableConv):
                block[1] = fuse_conv_bn_eval(block[1], block[2])
                block[2] = nn.Identity()