"""Compact CIFAR-10 classifier with learned vertical pooling."""
import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class SharedDepthwise(nn.Module):
    """Apply the same depthwise filters to both halves of the channels."""

    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.filter = nn.Conv2d(half, half, 3, padding=1, groups=half, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        # Treat the two channel halves as separate batch entries.
        halves = x.reshape(batch * 2, channels // 2, height, width)
        return self.filter(halves).reshape(batch, channels, height, width)

def separable(in_channels, out_channels, pointwise_groups=1):
    layers = [SharedDepthwise(in_channels)]
    if pointwise_groups > 1:
        layers.append(nn.ChannelShuffle(pointwise_groups))
    layers.extend([
        nn.Conv2d(
            in_channels, out_channels, 1, groups=pointwise_groups, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    ])
    return nn.Sequential(*layers)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(4),
            nn.SiLU(),
            nn.Conv2d(4, 8, (3, 1), padding=(1, 0), groups=2, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable(8, 12),
            nn.MaxPool2d(2),
            separable(12, 12, pointwise_groups=2),
            separable(12, 14, pointwise_groups=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.vertical_weight = nn.Parameter(torch.zeros(14))
        self.classifier = nn.Linear(14, 10)

    def fuse_for_inference(self):
        self.eval()
        for sequence in self.features.modules():
            if isinstance(sequence, nn.Sequential):
                for index in range(1, len(sequence)):
                    conv = sequence[index - 1]
                    norm = sequence[index]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        sequence[index - 1] = fuse_conv_bn_eval(conv, norm)
                        sequence[index] = nn.Identity()

    def forward(self, x):
        stripes = self.pool(self.features(x)).squeeze(-1)
        top, bottom = stripes.unbind(dim=-1)
        pooled = (top + bottom) * 0.5
        pooled = pooled + self.vertical_weight * (top - bottom)
        return self.classifier(pooled)