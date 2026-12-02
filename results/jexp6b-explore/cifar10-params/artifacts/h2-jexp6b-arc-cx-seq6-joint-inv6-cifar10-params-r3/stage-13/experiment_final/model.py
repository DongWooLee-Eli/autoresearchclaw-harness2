"""Compact CIFAR-10 classifier with a spatially pooled head."""

import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

def separable(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        ),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

def relative_linear(layer):
    # Represent the first nine logits relative to the last class.
    weight = layer.weight
    relative = nn.Linear(
        layer.in_features, layer.out_features - 1, bias=layer.bias is not None,
        device=weight.device, dtype=weight.dtype,
    )
    relative.weight.copy_(weight[:-1] - weight[-1])
    if layer.bias is not None:
        relative.bias.copy_(layer.bias[:-1] - layer.bias[-1])
    return relative

def slice_conv(layer, inputs=slice(None), outputs=slice(None)):
    weight = layer.weight[outputs][:, inputs]
    groups = weight.size(0) if layer.groups > 1 else 1
    compact = nn.Conv2d(
        weight.size(1) * groups, weight.size(0), layer.kernel_size,
        padding=layer.padding, groups=groups, bias=layer.bias is not None,
        device=weight.device, dtype=weight.dtype,
    ).to(memory_format=torch.channels_last)
    compact.weight.copy_(weight)
    if compact.bias is not None:
        compact.bias.copy_(layer.bias[outputs])
    return compact

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
        )
        self.stage1 = separable(8, 12)
        self.stage2 = separable(12, 16)
        self.refine = separable(16, 16)
        self.activate = nn.SiLU()
        self.downsample = nn.MaxPool2d(2)
        self.pool = nn.AvgPool2d((2, 4))
        self.classifier = nn.Linear(16, 10)
        self.spatial_contrast = nn.Sequential(
            nn.Linear(16, 2, bias=False),
            nn.Linear(2, 10, bias=False),
        )

    @torch.no_grad()
    def zero_stage1_channels(self, channels):
        norm = self.stage1[-1]
        norm.weight.index_fill_(0, channels, 0)
        norm.bias.index_fill_(0, channels, 0)

    @torch.no_grad()
    def fuse_for_inference(self, pruned):
        self.train(False)
        for block in (self.stem, self.stage1, self.stage2, self.refine):
            block[-2] = fuse_conv_bn_eval(block[-2], block[-1])
            del block[-1]

        keep = torch.ones(12, dtype=torch.bool, device=pruned.device)
        keep[pruned] = False
        self.stage1[-1] = slice_conv(self.stage1[-1], outputs=keep)
        self.stage2[0] = slice_conv(self.stage2[0], outputs=keep)
        self.stage2[1] = slice_conv(self.stage2[1], inputs=keep)
        self.classifier = relative_linear(self.classifier)
        self.spatial_contrast[-1] = relative_linear(self.spatial_contrast[-1])

    def forward(self, x):
        x = self.downsample(self.activate(self.stem(x)))
        x = self.downsample(self.activate(self.stage1(x)))
        x = self.downsample(self.activate(self.stage2(x)))
        x = self.activate(x + self.refine(x))
        top, bottom = self.pool(x).flatten(2).unbind(dim=2)
        average = (top + bottom) * 0.5
        contrast = (top - bottom) * 0.5
        logits = self.classifier(average) + self.spatial_contrast(contrast)
        if logits.shape[1] == 9:
            logits = nn.functional.pad(logits, (0, 1))
        return logits