import torch
from torch import nn
from torch.nn import functional as F

def conv_norm(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            conv_norm(in_channels, out_channels, stride=stride),
            nn.SiLU(inplace=True),
            conv_norm(out_channels, out_channels),
        )
        self.skip = (
            conv_norm(in_channels, out_channels, kernel_size=1, stride=stride)
            if stride != 1 or in_channels != out_channels else nn.Identity()
        )
        hidden = max(16, out_channels // 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, out_channels, 1),
        )
        nn.init.zeros_(self.channel_gate[-1].weight)
        nn.init.zeros_(self.channel_gate[-1].bias)
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.branch(x)
        gate = 2 * self.channel_gate(residual).sigmoid()
        return self.activation(residual * gate + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_norm(3, 32),
            nn.SiLU(inplace=True),
            conv_norm(32, 48),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fine = nn.Sequential(ResidualBlock(48, 80), ResidualBlock(80, 80))
        self.middle = nn.Sequential(
            ResidualBlock(80, 128, 2),
            ResidualBlock(128, 128),
            ResidualBlock(128, 128),
        )
        self.coarse = nn.Sequential(ResidualBlock(128, 224, 2), ResidualBlock(224, 224))
        self.layout = nn.Conv2d(224, 48, 1)
        self.head = nn.Sequential(
            nn.Linear(2 * (80 + 128 + 224) + 48 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        fine = self.fine(self.stem(x))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        pooled = []
        for level in (fine, middle, coarse):
            level = level.float()
            mean = level.mean(dim=(2, 3))
            mean_square = level.square().mean(dim=(2, 3))
            std = (mean_square - mean.square()).clamp_min(1e-6).sqrt()
            pooled.extend((mean, std))
        pooled.append(self.layout(F.avg_pool2d(coarse, 2)).flatten(1).float())
        return self.head(torch.cat(pooled, dim=1))