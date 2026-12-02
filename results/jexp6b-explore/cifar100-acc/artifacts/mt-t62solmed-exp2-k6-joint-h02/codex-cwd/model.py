import torch.nn as nn
import torch.nn.functional as F


def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )


class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.first = conv_bn(in_channels, out_channels)
        self.second = conv_bn(out_channels, out_channels)
        self.skip = conv_bn(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = F.max_pool2d(x, 2)
        return F.gelu(self.second(F.gelu(self.first(x))) + self.skip(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48),
            nn.GELU(),
            ResidualStage(48, 64),
            ResidualStage(64, 128),
            ResidualStage(128, 256),
        )
        self.classifier = nn.Linear(256, 100)

    def forward(self, x):
        x = self.features(x)
        pooled = x.mean(dim=(2, 3)) + 0.25 * x.amax(dim=(2, 3))
        return self.classifier(pooled)
