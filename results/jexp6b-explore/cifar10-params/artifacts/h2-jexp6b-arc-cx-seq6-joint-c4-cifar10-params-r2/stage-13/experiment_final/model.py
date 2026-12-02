"""Compact CIFAR-10 classifier with a spatially pooled readout."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_block(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        ),
        nn.BatchNorm2d(in_channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CrossDepthwise(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, 5))
        nn.init.uniform_(self.weight, -5 ** -0.5, 5 ** -0.5)
        self.register_parameter("bias", None)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        north, west, center, east, south = self.weight.unbind(dim=-1)
        zero = torch.zeros_like(center)
        kernel = torch.stack(
            (zero, north, zero, west, center, east, zero, south, zero), dim=-1
        ).reshape(-1, 1, 3, 3)
        x = F.conv2d(x, kernel, bias=self.bias, padding=1, groups=x.shape[1])
        return F.silu(self.norm(x))

    @torch.no_grad()
    def fuse_for_inference(self):
        norm = self.norm
        if isinstance(norm, nn.Identity):
            return
        scale = norm.weight * torch.rsqrt(norm.running_var + norm.eps)
        self.weight.mul_(scale[:, None, None])
        self.bias = nn.Parameter(norm.bias - norm.running_mean * scale)
        self.norm = nn.Identity()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(3, 12, 2, bias=False),
                nn.BatchNorm2d(12),
                nn.SiLU(inplace=True),
            ),
            nn.MaxPool2d(3, stride=2, padding=1),
            separable_block(12, 16),
            nn.MaxPool2d(2),
            separable_block(16, 24, pointwise_groups=2),
        )
        self.refine = CrossDepthwise(24)
        self.downsample = nn.MaxPool2d(2)
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.pool_logits = nn.Parameter(torch.zeros(24))
        self.classifier = nn.Linear(24, 10)

    def forward(self, x):
        features = self.net(x.mul(2).sub(1))
        features = self.downsample(features + self.refine(features))
        features = self.pool(features).squeeze(-1)
        top, bottom = features.unbind(dim=-1)
        pooled = torch.lerp(bottom, top, self.pool_logits.sigmoid())
        return self.classifier(pooled)

    def fuse_for_inference(self):
        self.eval()
        self.refine.fuse_for_inference()
        for block in self.net:
            if isinstance(block, nn.Sequential):
                for index, layer in enumerate(block):
                    if isinstance(layer, nn.BatchNorm2d):
                        block[index - 1] = fuse_conv_bn_eval(block[index - 1], layer)
                        block[index] = nn.Identity()