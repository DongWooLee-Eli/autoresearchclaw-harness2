"""Wide residual classifier with a fixed patch-whitening stem."""
import torch
import torch.nn.functional as F
from torch import nn

def conv_norm(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            conv_norm(channels, channels),
            nn.GELU(),
            conv_norm(channels, channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.2)

    def forward(self, x):
        return F.gelu(x + self.residual(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self, whitening):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.weight = nn.Parameter(whitening, requires_grad=False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_norm(24, 64),
            nn.GELU(),
            Stage(64, 128, depth=2),
            Stage(128, 256, depth=3),
            Stage(256, 512, depth=3),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(1024, 10))

    def forward(self, x):
        x = self.whiten(F.pad(x, (0, 1, 0, 1)))
        x = self.features(x)
        average = x.mean(dim=(2, 3))
        maximum = x.amax(dim=(2, 3))
        return self.classifier(torch.cat((average, maximum), dim=1))