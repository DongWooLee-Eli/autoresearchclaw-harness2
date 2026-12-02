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
            else nn.Sequential(
                nn.AvgPool2d(stride),
                conv_bn(in_channels, out_channels, 1),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.act(self.conv1(x))) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48, 3),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(48, 96, stride=2),
            ResidualBlock(96, 96),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(96, 160, stride=2),
            ResidualBlock(160, 160),
            ResidualBlock(160, 160),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(160, 256, stride=2),
            ResidualBlock(256, 256),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(832),
            nn.Linear(832, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        detail = self.stage2(self.stage1(self.stem(x)))
        context = self.stage3(detail)
        detail = detail.float()
        detail_mean = detail.mean(dim=(2, 3))
        detail_std = detail.var(dim=(2, 3), unbiased=False).add(1e-5).sqrt()
        pooled = torch.cat(
            (
                detail_mean,
                detail_std,
                context.mean(dim=(2, 3)),
                context.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.head(pooled)