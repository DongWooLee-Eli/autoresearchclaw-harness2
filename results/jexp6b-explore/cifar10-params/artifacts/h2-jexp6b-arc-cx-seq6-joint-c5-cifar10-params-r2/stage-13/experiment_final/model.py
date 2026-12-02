"""Compact CIFAR-10 classifier with foldable inference normalization."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_conv(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
    )

class ChannelAffine(nn.Module):
    def __init__(self, norm):
        super().__init__()
        scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        bias = norm.bias - norm.running_mean * scale
        self.register_buffer("scale", scale.view(1, -1, 1, 1))
        self.register_buffer("bias", bias.view(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.bias

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, 1, bias=False),
            separable_conv(6, 8),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable_conv(8, 16),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.shared_conv = separable_conv(16, 16, pointwise_groups=4)
        self.norm_8 = nn.BatchNorm2d(16)
        self.norm_4 = nn.BatchNorm2d(16)
        self.vertical_weight = nn.Parameter(torch.zeros(16))
        self.classifier = nn.Linear(16, 10)

    @torch.no_grad()
    def prepare_for_inference(self):
        self.eval()
        for conv_index, norm_index in ((1, 2), (5, 6)):
            pointwise = self.stem[conv_index]
            pointwise[1] = fuse_conv_bn_eval(pointwise[1], self.stem[norm_index])
            self.stem[norm_index] = nn.Identity()
        self.norm_8 = ChannelAffine(self.norm_8)
        self.norm_4 = ChannelAffine(self.norm_4)

    def forward(self, x):
        x = self.stem(x)
        x = F.silu(x + self.norm_8(self.shared_conv(x)))
        x = F.channel_shuffle(F.max_pool2d(x, 2), 4)
        x = F.silu(x + self.norm_4(self.shared_conv(x)))
        bands = F.avg_pool2d(x, (2, 4)).squeeze(-1)
        upper, lower = bands.unbind(dim=-1)
        pooled = (upper + lower) * 0.5
        pooled = pooled + self.vertical_weight * (upper - lower)
        return self.classifier(pooled)