"""Compact CIFAR-10 classifier with 1,741 parameter and buffer elements after fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

def separable_projection(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=False,
        ),
        nn.BatchNorm2d(in_channels, affine=False),
        nn.SiLU(),
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            groups=pointwise_groups,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

def fuse_conv_bn_pairs(sequence):
    layers = []
    for layer in sequence:
        if isinstance(layer, nn.BatchNorm2d):
            layers[-1] = fuse_conv_bn_eval(layers[-1], layer)
        elif isinstance(layer, nn.Sequential):
            layers.append(fuse_conv_bn_pairs(layer))
        else:
            layers.append(layer)
    return nn.Sequential(*layers).eval()

class RelativeClassifier(nn.Module):
    """Represent each logit relative to the final class."""

    def __init__(self, classifier):
        super().__init__()
        weight = classifier.weight.detach()
        bias = classifier.bias.detach()
        self.weight = nn.Parameter(weight[:-1] - weight[-1:])
        self.bias = nn.Parameter(bias[:-1] - bias[-1:])

    def forward(self, features):
        relative_logits = F.linear(features, self.weight, self.bias)
        return F.pad(relative_logits, (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable_projection(12, 20),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable_projection(20, 24, pointwise_groups=2),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(2),
        )
        self.refine = separable_projection(24, 24, pointwise_groups=8)
        self.classifier = nn.Linear(24, 10)

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        self.features = fuse_conv_bn_pairs(self.features)
        self.refine = fuse_conv_bn_pairs(self.refine)
        if isinstance(self.classifier, nn.Linear):
            self.classifier = RelativeClassifier(self.classifier).eval()

    def forward(self, x):
        features = self.features(x)
        features = F.silu(features + self.refine(features))
        average = features.mean(dim=(2, 3))
        maximum = features.amax(dim=(2, 3))
        return self.classifier(0.75 * average + 0.25 * maximum)