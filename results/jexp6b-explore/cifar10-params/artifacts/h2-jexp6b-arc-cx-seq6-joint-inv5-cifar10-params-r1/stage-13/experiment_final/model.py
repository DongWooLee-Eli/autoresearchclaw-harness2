"""Compact CIFAR-10 classifier with shared residual filters."""

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_bn(in_channels, out_channels, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, 3, padding=1, groups=groups, bias=False
        ),
        nn.BatchNorm2d(out_channels),
    )

class ChannelAffine(nn.Module):
    """Inference form of batch normalization after a shared convolution."""

    def __init__(self, norm):
        super().__init__()
        scale = norm.weight * (norm.running_var + norm.eps).rsqrt()
        bias = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("bias", bias.view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.bias

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_bn(3, 16)
        self.local = conv_bn(16, 16, groups=4)
        self.expand = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False),
            nn.BatchNorm2d(16),
        )
        self.shared = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 16, 1, groups=4, bias=False),
        )
        self.mid_norm = nn.BatchNorm2d(16)
        self.deep_norm = nn.BatchNorm2d(16)
        self.refine_norm = nn.BatchNorm2d(16)
        self.shuffle = nn.ChannelShuffle(4)
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Linear(16, 10)

    @torch.no_grad()
    def fuse_for_inference(self):
        self.train(False)
        self.stem = fuse_conv_bn_eval(self.stem[0], self.stem[1])
        self.local = fuse_conv_bn_eval(self.local[0], self.local[1])
        self.expand = nn.Sequential(
            self.expand[0], fuse_conv_bn_eval(self.expand[1], self.expand[2])
        )
        self.mid_norm = ChannelAffine(self.mid_norm)
        self.deep_norm = ChannelAffine(self.deep_norm)
        self.refine_norm = ChannelAffine(self.refine_norm)

    def forward(self, x):
        x = self.pool(self.stem(x).relu())
        x = (x + self.local(x)).relu()
        x = self.expand(x).relu()
        x = (x + self.mid_norm(self.shared(x))).relu()
        # Change which channels are grouped together between passes.
        x = self.shuffle(self.pool(x))
        x = (x + self.deep_norm(self.shared(x))).relu()
        x = self.shuffle(x)
        x = (x + self.refine_norm(self.shared(x))).relu()
        features = x.mean(dim=(2, 3)) + 0.25 * x.amax(dim=(2, 3))
        return self.classifier(features)