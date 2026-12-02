"""CIFAR-10 classifier with depthwise spatial filtering."""

import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, groups=3, bias=False),
            nn.Conv2d(12, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.spatial_mix = nn.Conv2d(12, 12, 2, groups=12, bias=False)
        nn.init.constant_(self.spatial_mix.weight, 0.25)
        self.classifier = nn.Linear(12, 10)

    def fuse_for_inference(self):
        self.eval()
        features = self.features
        for index in range(len(features) - 1):
            conv, norm = features[index], features[index + 1]
            if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                features[index] = fuse_conv_bn_eval(conv, norm)
                features[index + 1] = nn.Identity()
        return self

    def forward(self, x):
        regions = self.pool(self.features(x))
        return self.classifier(self.spatial_mix(regions).flatten(1))