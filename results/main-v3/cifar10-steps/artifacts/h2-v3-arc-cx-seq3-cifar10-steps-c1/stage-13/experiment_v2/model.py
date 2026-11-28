import torch.nn as nn

def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )

class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            block(channels, channels),
            block(channels, channels),
        )

    def forward(self, x):
        return x + self.layers(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(3, 64),
            block(64, 128),
            nn.MaxPool2d(2),
            Residual(128),
            block(128, 256),
            nn.MaxPool2d(2),
            block(256, 256),
            nn.MaxPool2d(2),
            Residual(256),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)