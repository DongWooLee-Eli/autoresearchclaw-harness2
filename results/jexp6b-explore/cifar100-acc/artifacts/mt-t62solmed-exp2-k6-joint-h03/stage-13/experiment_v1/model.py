import torch.nn as nn

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.MaxPool2d(2),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )
        self.activation = nn.GELU()
        nn.init.constant_(self.residual[-1][-1].weight, 0.1)

    def forward(self, x):
        x = self.down(x)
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
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(256, 100),
        )

    def forward(self, x):
        return self.head(self.features(x))