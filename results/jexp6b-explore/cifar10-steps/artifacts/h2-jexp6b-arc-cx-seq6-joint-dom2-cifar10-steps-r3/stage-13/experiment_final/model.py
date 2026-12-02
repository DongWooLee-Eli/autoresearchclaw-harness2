"""Compact CIFAR-10 classifier with train-fitted patch whitening."""
import torch
from torch import nn
from torch.nn import functional as F

def stage(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        self.register_buffer("whitening_filters", whitening_filters)
        self.first = stage(24, 48)
        self.second = stage(48, 96)
        self.third = stage(96, 192)
        self.head = nn.Linear(96 + 4 * 192, 10)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening_filters, padding=1))
        middle = self.second(self.first(x))
        local = middle.mean(dim=(2, 3))
        deep = F.avg_pool2d(self.third(middle), 2).flatten(1)
        return self.head(torch.cat((local, deep), dim=1))