"""CIFAR-10 CNN with a fixed whitening stem and a multiscale classifier."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2, ceil_mode=True)
        self.project_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)

    def forward(self, x):
        base = self.project_norm(self.pool(self.project(x)))
        residual = self.refine_norm(self.refine(F.gelu(base)))
        return F.gelu(base + 0.5 * residual)

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, kernel_size=2, device=whitening_filters.device)
        with torch.no_grad():
            self.stem.weight.copy_(whitening_filters)
            self.stem.bias.zero_()
        self.stem.weight.requires_grad_(False)

        self.group1 = ConvGroup(24, 48)
        self.group2 = ConvGroup(48, 96)
        self.group3 = ConvGroup(96, 128)
        self.classifier = nn.Linear(4 * 48 + 4 * 96 + 2 * 128, 10)

    def forward(self, x):
        shallow = self.group1(F.gelu(self.stem(x)))
        middle = self.group2(shallow)
        deep = self.group3(middle)
        features = torch.cat(
            (
                F.avg_pool2d(shallow, 8).flatten(1),
                F.avg_pool2d(middle, 4).flatten(1),
                deep.mean(dim=(2, 3)),
                deep.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)