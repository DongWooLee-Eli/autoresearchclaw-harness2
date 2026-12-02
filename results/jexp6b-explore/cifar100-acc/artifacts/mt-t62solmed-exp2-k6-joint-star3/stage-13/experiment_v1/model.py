"""Residual convolutional classifier for 32-by-32 images."""
import torch
from torch import nn

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.MaxPool2d(2),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.1)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.downsample(x)
        return self.activation(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48),
            nn.GELU(),
            Stage(48, 64),
            Stage(64, 128),
            Stage(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(512, 100),
        )

    def forward(self, x):
        x = self.features(x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled)