import torch
import torch.nn as nn

def conv_norm(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.pool = nn.AvgPool2d(2) if downsample else nn.Identity()
        self.conv1 = conv_norm(in_channels, out_channels)
        self.conv2 = conv_norm(out_channels, out_channels)
        self.skip = (
            conv_norm(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )
        self.activation = nn.ReLU(inplace=True)
        nn.init.constant_(self.conv2[-1].weight, 0.2)

    def forward(self, x):
        x = self.pool(x)
        residual = self.conv2(self.activation(self.conv1(x)))
        return self.activation(residual + self.skip(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_norm(3, 48), nn.ReLU(inplace=True))
        self.stage1 = ResidualBlock(48, 48)
        self.stage2 = nn.Sequential(
            ResidualBlock(48, 96, downsample=True),
            ResidualBlock(96, 96),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(96, 160, downsample=True),
            ResidualBlock(160, 160),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(160, 224, downsample=True),
            ResidualBlock(224, 224),
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(160 + 2 * 224),
            nn.Dropout(0.15),
            nn.Linear(160 + 2 * 224, 10),
        )

    def forward(self, x):
        x = self.stage2(self.stage1(self.stem(x)))
        texture = self.stage3(x)
        semantic = self.stage4(texture)
        features = torch.cat(
            (
                texture.mean(dim=(2, 3)),
                semantic.mean(dim=(2, 3)),
                semantic.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)