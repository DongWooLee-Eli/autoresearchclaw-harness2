"""Wide residual CIFAR-10 classifier with training-set patch whitening."""

import torch.nn as nn
import torch.nn.functional as F

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.shortcut = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.shortcut(x) + self.residual(x))

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        self.register_buffer("whitening_filters", whitening_filters)
        self.stem = nn.Sequential(
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.features = nn.Sequential(
            ResidualStage(48, 96),
            ResidualStage(96, 192),
            ResidualStage(192, 384),
        )
        self.classifier = nn.Linear(384, 10)

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = F.conv2d(x, self.whitening_filters)
        x = self.features(self.stem(x))
        return self.classifier(x.mean(dim=(2, 3)))