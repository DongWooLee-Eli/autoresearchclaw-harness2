"""Compact CIFAR-10 classifier with a spatially pooled head."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
        nn.MaxPool2d(2),
    )

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        ),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_block(3, 8)
        self.features = nn.Sequential(
            nn.Conv2d(8, 6, (3, 1), padding=(1, 0), bias=False),
            nn.Conv2d(6, 12, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.expand = separable_conv(12, 20)
        self.refine = nn.Sequential(
            nn.Conv2d(20, 20, 3, padding=1, groups=20, bias=False),
            nn.Conv2d(20, 6, 1, bias=False),
            nn.Conv2d(6, 20, 1, bias=False),
            nn.BatchNorm2d(20),
        )
        self.classifier = nn.Linear(20 * 3, 10)

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for block, conv_index in (
            (self.stem, 0),
            (self.features, 1),
            (self.expand, 1),
            (self.refine, 2),
        ):
            bn_index = conv_index + 1
            block[conv_index] = fuse_conv_bn_eval(block[conv_index], block[bn_index])
            block[bn_index] = nn.Identity()

        # Subtract the last class score from every score before inference.
        weight, bias = self.classifier.weight, self.classifier.bias
        relative_head = nn.Linear(
            self.classifier.in_features, 9, device=weight.device, dtype=weight.dtype
        )
        relative_head.weight.copy_(weight[:-1] - weight[-1:])
        relative_head.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = relative_head.eval()

    def forward(self, x):
        x = self.features(self.stem(x))
        x = F.silu(self.expand(x))
        x = F.silu(x + self.refine(x))
        spatial = F.avg_pool2d(x, kernel_size=(4, 8)).flatten(1)
        strongest = x.amax(dim=(2, 3))
        logits = self.classifier(torch.cat((spatial, strongest), dim=1))
        if self.classifier.out_features == 9:
            logits = F.pad(logits, (0, 1))
        return logits