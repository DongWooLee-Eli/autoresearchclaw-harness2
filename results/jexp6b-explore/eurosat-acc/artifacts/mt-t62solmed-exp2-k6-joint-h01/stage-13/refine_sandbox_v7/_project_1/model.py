import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.SiLU(inplace=True)
        nn.init.constant_(self.features[-1].weight, 0.2)

    def forward(self, x):
        return self.activation(self.features(x) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
        )
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            ResidualBlock(96, 96),
        )
        self.stage2 = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(96, 160),
            ResidualBlock(160, 160),
        )
        self.stage3 = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(160, 256),
            ResidualBlock(256, 256),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(96 + 160 + 256),
            nn.Linear(96 + 160 + 256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        fine = self.stage1(self.stem(x))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        pooled = torch.cat(
            [features.mean(dim=(2, 3)) for features in (fine, middle, coarse)],
            dim=1,
        )
        return self.head(pooled)