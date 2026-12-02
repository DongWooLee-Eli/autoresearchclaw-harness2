import torch
from torch import nn

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.project_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.GELU()
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)

    def forward(self, x):
        x = self.activation(self.project_norm(self.pool(self.project(x))))
        return self.activation(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2)
        with torch.no_grad():
            self.whiten.weight.copy_(filters)
            self.whiten.bias.zero_()
        self.whiten.weight.requires_grad_(False)

        self.features = nn.Sequential(
            nn.GELU(),
            ConvStage(24, 128),
            ConvStage(128, 256),
            ConvStage(256, 512),
        )
        self.classifier = nn.Linear(512, 10)

    def forward(self, x):
        x = self.features(self.whiten(x))
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(x)