"""Residual classifier for 32 by 32 RGB satellite images."""
import torch
from torch import nn
from torch.nn import functional as F


def conv_bn(in_channels, out_channels, kernel_size):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = conv_bn(in_channels, out_channels, 3)
        self.conv2 = conv_bn(out_channels, out_channels, 3)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, 1)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.conv2(self.act(self.conv1(x)))
        return self.act(residual + self.shortcut(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48, 3),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            ResidualBlock(96, 96),
            nn.MaxPool2d(2),
            ResidualBlock(96, 192),
            ResidualBlock(192, 192),
            ResidualBlock(192, 192),
            nn.MaxPool2d(2),
            ResidualBlock(192, 320),
            ResidualBlock(320, 320),
        )
        self.classifier = nn.Linear(640, 10)
        with torch.random.fork_rng(devices=[]):
            self.projector = nn.Sequential(
                nn.Linear(640, 256), nn.SiLU(), nn.Linear(256, 128)
            )
            self.prototypes = nn.Parameter(torch.randn(10, 3, 128))

    def forward(self, x, return_auxiliary=False):
        x = self.features(x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        logits = self.classifier(pooled)
        embeddings = self.projector(pooled)
        queries = F.normalize(embeddings.float(), dim=1)
        keys = F.normalize(self.prototypes.flatten(0, 1), dim=1)
        similarities = (queries @ keys.T).float().reshape(x.size(0), 10, 3)
        prototype_logits = (12.0 * similarities).logsumexp(dim=2)
        if return_auxiliary:
            return logits, embeddings, prototype_logits
        return 0.75 * logits.float() + 0.25 * prototype_logits
