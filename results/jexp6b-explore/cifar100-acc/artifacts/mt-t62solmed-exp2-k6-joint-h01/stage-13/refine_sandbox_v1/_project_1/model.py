"""Residual convolutional classifier for 32-by-32 images."""

from torch import cat, nn
from torch.nn import functional as F

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels)
        self.conv2 = conv_bn(out_channels, out_channels)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return F.gelu(self.conv2(F.gelu(self.conv1(x))) + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48),
            nn.GELU(),
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            nn.MaxPool2d(2),
            ResidualBlock(96, 192),
            nn.MaxPool2d(2),
            ResidualBlock(192, 256),
            ResidualBlock(256, 256),
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(5 * 256),
            nn.Dropout(0.15),
            nn.Linear(5 * 256, 100),
        )

    def forward(self, x):
        x = self.features(x)
        spatial = F.avg_pool2d(x, 2).flatten(1)
        peaks = x.amax(dim=(2, 3))
        return self.classifier(cat((spatial, peaks), dim=1))