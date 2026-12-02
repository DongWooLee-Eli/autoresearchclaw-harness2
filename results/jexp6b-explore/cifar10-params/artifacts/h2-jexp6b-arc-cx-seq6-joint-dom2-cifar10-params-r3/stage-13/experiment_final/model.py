"""Compact CIFAR-10 classifier with a compressible middle convolution."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = self.block(3, 8)
        self.middle = nn.Sequential(
            nn.Conv2d(8, 7, (3, 1), padding=(1, 0), bias=False),
            nn.Conv2d(7, 12, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
        )
        self.deep = self.block(12, 16, groups=4)
        self.classifier = nn.Linear(12 * 2 + 16 * 5, 10)

    @staticmethod
    def block(in_channels, out_channels, groups=1):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @torch.no_grad()
    def compress_middle(self, rank):
        vertical, horizontal = self.middle[:2]
        vertical_matrix = vertical.weight.flatten(1)
        horizontal_matrix = horizontal.weight.permute(0, 3, 1, 2).reshape(
            36, vertical.out_channels
        )
        u, s, vh = torch.linalg.svd(
            horizontal_matrix @ vertical_matrix, full_matrices=False
        )
        scale = s[:rank].sqrt()
        placement = {"device": vertical.weight.device, "dtype": vertical.weight.dtype}
        narrow_vertical = nn.Conv2d(
            8, rank, (3, 1), padding=(1, 0), bias=False, **placement
        ).to(memory_format=torch.channels_last)
        narrow_horizontal = nn.Conv2d(
            rank, 12, (1, 3), padding=(0, 1), bias=False, **placement
        ).to(memory_format=torch.channels_last)
        narrow_vertical.weight.copy_((scale[:, None] * vh[:rank]).reshape(rank, 8, 3, 1))
        narrow_horizontal.weight.copy_(
            (u[:, :rank] * scale).reshape(12, 3, rank, 1).permute(0, 2, 3, 1)
        )
        self.middle[0] = narrow_vertical
        self.middle[1] = narrow_horizontal

    @torch.no_grad()
    def prepare_for_inference(self):
        self.eval()
        for name in ("stem", "middle", "deep"):
            *prefix, conv, norm, activation = getattr(self, name)
            fused = nn.Sequential(*prefix, fuse_conv_bn_eval(conv, norm), activation)
            setattr(self, name, fused)

        weight, bias = self.classifier.weight, self.classifier.bias
        relative = nn.Linear(
            weight.shape[1], 9, device=weight.device, dtype=weight.dtype
        )
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = nn.Sequential(relative, nn.ConstantPad1d((0, 1), 0.0))

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 2)
        middle = self.middle(x)
        deep = self.deep(F.max_pool2d(middle, 2))
        features = torch.cat(
            (
                F.avg_pool2d(middle, (8, 16)).flatten(1),
                F.avg_pool2d(deep, 4).flatten(1),
                deep.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)