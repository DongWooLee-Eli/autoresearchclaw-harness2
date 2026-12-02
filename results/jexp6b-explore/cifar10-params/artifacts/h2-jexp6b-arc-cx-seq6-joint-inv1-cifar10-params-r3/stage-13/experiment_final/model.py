"""Compact CIFAR-10 classifier with a top-and-bottom pooling head."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1, groups=4, bias=False),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.classifier = nn.Linear(12 * 2, 10)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        layers = []
        for layer in self.features:
            if isinstance(layer, nn.BatchNorm2d):
                layers[-1] = fuse_conv_bn_eval(layers[-1], layer)
            else:
                layers.append(layer)
        self.features = nn.Sequential(*layers).eval()

        # A common shift of all logits leaves the predicted class unchanged.
        weight = self.classifier.weight
        bias = self.classifier.bias
        relative = nn.Linear(
            self.classifier.in_features, self.classifier.out_features - 1,
            device=weight.device, dtype=weight.dtype,
        )
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = nn.Sequential(
            relative, nn.ConstantPad1d((0, 1), 0.0),
        ).eval()