"""Residual classifier for 32 by 32 RGB satellite images."""
import torch
from torch import nn

def conv_bn(in_channels, out_channels, kernel_size, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size // 2) * dilation, dilation=dilation, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels, 3)
        self.conv2 = conv_bn(out_channels, out_channels, 3, dilation=dilation)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, 1)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.conv2(self.act(self.conv1(x)))
        return self.act(residual + self.shortcut(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48, 3),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            ResidualBlock(96, 96),
        )
        self.coarse = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(96, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            nn.MaxPool2d(2),
            ResidualBlock(192, 320),
            ResidualBlock(320, 320),
        )
        self.classifier = nn.Linear(640, 10)
        self.fine = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(96, 128),
            ResidualBlock(128, 192),
            ResidualBlock(192, 192, dilation=2),
            ResidualBlock(192, 256, dilation=2),
        )
        self.fine_classifier = nn.Linear(512, 10)

    @staticmethod
    def pool(x):
        return torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)

    def forward(self, x, return_branches=False):
        x = self.stem(x)
        coarse_logits = self.classifier(self.pool(self.coarse(x)))
        fine_logits = self.fine_classifier(self.pool(self.fine(x)))
        if return_branches:
            return coarse_logits, fine_logits
        return 0.5 * (coarse_logits.float() + fine_logits.float())