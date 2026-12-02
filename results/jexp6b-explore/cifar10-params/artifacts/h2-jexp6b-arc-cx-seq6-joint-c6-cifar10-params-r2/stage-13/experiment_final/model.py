"""Compact spatial classifier with a shared depthwise convolution."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ChannelAffine(nn.Module):
    """Frozen batch normalization for a shared convolution's output."""

    def __init__(self, norm):
        super().__init__()
        with torch.no_grad():
            scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
            bias = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("bias", bias.view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.bias

class RelativeClassifier(nn.Module):
    """Store nine logits relative to the tenth class."""

    def __init__(self, classifier):
        super().__init__()
        weight = classifier.weight.detach()
        bias = classifier.bias.detach()
        self.weight = nn.Parameter(weight[:-1] - weight[-1], requires_grad=False)
        self.bias = nn.Parameter(bias[:-1] - bias[-1], requires_grad=False)

    def forward(self, x):
        logits = nn.functional.linear(x, self.weight, self.bias)
        return torch.cat((logits, torch.zeros_like(logits[:, :1])), dim=1)

def depthwise(channels):
    return nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

def projection(in_channels, out_channels, groups=1):
    return nn.Sequential(
        nn.SiLU(),
        nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            depthwise(8),
            nn.BatchNorm2d(8),
            projection(8, 12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            depthwise(12),
            nn.BatchNorm2d(12),
            projection(12, 16),
            nn.SiLU(),
        )
        self.shared = depthwise(16)
        self.first_norm = nn.BatchNorm2d(16)
        self.second_norm = nn.BatchNorm2d(16)
        self.first_projection = projection(16, 16, groups=4)
        self.second_projection = projection(16, 16, groups=2)
        self.activation = nn.SiLU()
        self.pool = nn.MaxPool2d(2)
        self.bands = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(24, 10)

    def forward(self, x):
        x = self.stem(x)
        y = self.first_projection(self.first_norm(self.shared(x)))
        x = self.pool(self.activation(y + x))
        y = self.second_projection(self.second_norm(self.shared(x)))
        bands = self.bands(self.pool(self.activation(y))).squeeze(-1)
        global_features = bands.mean(dim=-1)
        vertical_features = bands[:, :8, 0] - bands[:, :8, 1]
        return self.classifier(torch.cat((global_features, vertical_features), dim=1))

    def fuse_for_inference(self):
        self.eval()
        self.first_norm = ChannelAffine(self.first_norm)
        self.second_norm = ChannelAffine(self.second_norm)
        self.classifier = RelativeClassifier(self.classifier)
        for layers in list(self.modules()):
            if isinstance(layers, nn.Sequential):
                for i in range(len(layers) - 1):
                    if isinstance(layers[i], nn.Conv2d) and isinstance(
                        layers[i + 1], nn.BatchNorm2d
                    ):
                        layers[i] = fuse_conv_bn_eval(layers[i], layers[i + 1])
                        layers[i + 1] = nn.Identity()