import torch
from torch import nn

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
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.branch(x) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_norm(3, 48),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fine = ResidualBlock(48, 64)
        self.middle = nn.Sequential(ResidualBlock(64, 112, 2), ResidualBlock(112, 112))
        self.coarse = nn.Sequential(ResidualBlock(112, 192, 2), ResidualBlock(192, 192))
        self.head = nn.Sequential(
            nn.Linear(64 + 112 + 192, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(192, 10),
        )

    def forward(self, x):
        fine = self.fine(self.stem(x))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        pooled = torch.cat([level.mean(dim=(2, 3)) for level in (fine, middle, coarse)], dim=1)
        return self.head(pooled)