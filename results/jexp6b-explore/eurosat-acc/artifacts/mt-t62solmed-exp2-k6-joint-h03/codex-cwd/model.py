"""Residual classifier for 32 × 32 RGB satellite imagery."""

import torch
from torch import nn


def conv_bn(in_channels, out_channels, kernel_size, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels, 3, stride)
        self.conv2 = conv_bn(out_channels, out_channels, 3)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else conv_bn(in_channels, out_channels, 1, stride)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.act(self.conv1(x))) + self.skip(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 32, 3),
            nn.SiLU(inplace=True),
            ResidualBlock(32, 32),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(640),
            nn.Dropout(0.1),
            nn.Linear(640, 10),
        )

        self.texture_head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 10),
        )
        nn.init.zeros_(self.texture_head[-1].weight)
        nn.init.zeros_(self.texture_head[-1].bias)

    def forward(self, x):
        fine = self.stage1(self.stem(x))
        detail = self.stage2(fine)
        context = self.stage3(detail)
        pooled = torch.cat(
            (
                detail.mean(dim=(2, 3)),
                context.mean(dim=(2, 3)),
                context.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        fine = fine.float()
        detail = detail.float()
        # Neighbor differences distinguish coarse patterns from fine texture.
        horizontal = fine.diff(dim=3).square().mean(dim=(2, 3))
        vertical = fine.diff(dim=2).square().mean(dim=(2, 3))
        local_contrast = ((horizontal + vertical) * 0.5 + 1e-5).sqrt()
        texture = torch.cat(
            (
                fine.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt(),
                detail.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt(),
                local_contrast,
            ),
            dim=1,
        )
        return self.head(pooled) + self.texture_head(texture)
