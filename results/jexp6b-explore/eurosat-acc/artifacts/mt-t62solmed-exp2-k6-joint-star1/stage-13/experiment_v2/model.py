"""Residual classifier for 32 by 32 RGB satellite images."""
import torch
from torch import nn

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
        self.stages = nn.ModuleList(
            [
                nn.Sequential(conv_bn(3, 48, 3), nn.SiLU(inplace=True), ResidualBlock(48, 48)),
                nn.Sequential(nn.MaxPool2d(2), ResidualBlock(48, 96), ResidualBlock(96, 96)),
                nn.Sequential(nn.MaxPool2d(2), ResidualBlock(96, 192), ResidualBlock(192, 192)),
                nn.Sequential(nn.MaxPool2d(2), ResidualBlock(192, 256)),
            ]
        )
        texture_dim = 2 * (48 + 96 + 192)
        self.texture_norm = nn.BatchNorm1d(texture_dim)
        self.classifier = nn.Linear(512 + texture_dim, 10)

    def forward(self, x):
        texture = []
        for stage in self.stages[:-1]:
            x = stage(x)
            variance, mean = torch.var_mean(x.float(), dim=(2, 3), unbiased=False)
            texture.extend((mean, (variance + 1e-5).sqrt()))
        texture = self.texture_norm(torch.cat(texture, dim=1))
        x = self.stages[-1](x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3)), texture), dim=1)
        return self.classifier(pooled)