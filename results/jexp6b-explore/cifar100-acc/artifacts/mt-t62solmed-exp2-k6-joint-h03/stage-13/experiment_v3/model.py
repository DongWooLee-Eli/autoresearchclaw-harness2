import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv_bn(channels, channels),
            nn.GELU(),
            conv_bn(channels, channels),
        )
        nn.init.constant_(self.branch[-1][-1].weight, 0.2)

    def forward(self, x):
        return F.gelu(x + self.branch(x))

def stage(in_channels, out_channels, blocks):
    return nn.Sequential(
        conv_bn(in_channels, out_channels),
        nn.MaxPool2d(2),
        nn.GELU(),
        *(ResidualBlock(out_channels) for _ in range(blocks)),
    )

class CNN(nn.Module):
    def __init__(self, whitening_weights):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2, padding=1)
        self.whiten.weight = nn.Parameter(whitening_weights, requires_grad=False)
        nn.init.zeros_(self.whiten.bias)

        self.stage1 = stage(24, 80, 1)
        self.stage2 = stage(80, 160, 2)
        self.stage3 = stage(160, 320, 2)
        self.context = nn.Sequential(
            nn.Conv2d(160, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(320 * 5 + 64),
            nn.Dropout(0.15),
            nn.Linear(320 * 5 + 64, 100),
        )

    def forward(self, x):
        x = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(x)
        x = self.stage3(middle)
        spatial = F.adaptive_avg_pool2d(x, 2).flatten(1)
        strongest = x.amax(dim=(2, 3))
        context = self.context(middle).mean(dim=(2, 3))
        return self.head(torch.cat((spatial, strongest, context), dim=1))