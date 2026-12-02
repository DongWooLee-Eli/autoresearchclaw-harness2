"""Compact convolutional classifier for CIFAR-10."""

import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 12, 3, padding=1, groups=12, bias=False),
            nn.Conv2d(12, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 1, groups=2, bias=False),
            nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(2),
            nn.Conv2d(24, 24, 2, groups=24, bias=False),
            nn.Flatten(),
            nn.Linear(24, 10),
        )

        # Start with equal weights for the four spatial regions.
        nn.init.constant_(self.net[-3].weight, 0.25)

    def fold_batch_norm(self):
        self.train(False)
        layers = []
        for layer in self.net:
            if isinstance(layer, nn.BatchNorm2d):
                layers[-1] = fuse_conv_bn_eval(layers[-1], layer)
            else:
                layers.append(layer)
        self.net = nn.Sequential(*layers).train(False)

    def forward(self, x):
        return self.net(x * 4.0 - 2.0)