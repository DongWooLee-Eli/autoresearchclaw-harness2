import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = conv_bn(in_channels, out_channels)
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.2)

    def forward(self, x):
        x = F.gelu(F.max_pool2d(self.project(x), 2))
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self, whitening_weights):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2, padding=1, bias=False)
        self.whiten.weight = nn.Parameter(whitening_weights, requires_grad=False)
        self.features = nn.Sequential(
            Stage(24, 64),
            Stage(64, 128),
            Stage(128, 256),
            conv_bn(256, 320),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(320 * 5),
            nn.Dropout(0.12),
            nn.Linear(320 * 5, 100),
        )

    def forward(self, x):
        x = self.features(F.gelu(self.whiten(x)))
        spatial = F.adaptive_avg_pool2d(x, 2).flatten(1)
        strongest = x.amax(dim=(2, 3))
        return self.head(torch.cat((spatial, strongest), dim=1))