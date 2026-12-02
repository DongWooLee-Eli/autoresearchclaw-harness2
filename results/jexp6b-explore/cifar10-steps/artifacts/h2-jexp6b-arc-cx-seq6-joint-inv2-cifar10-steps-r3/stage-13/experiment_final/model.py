"""Compact CIFAR-10 classifier with a fixed patch-whitening convolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def whitening_filters(images):
    covariance = torch.zeros((12, 12), device=images.device)
    count = 0
    for batch in images.split(256):
        patches = F.unfold(batch, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        covariance.addmm_(patches.T, patches)
        count += patches.shape[0]
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance / count)
    filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters))

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        with torch.no_grad():
            self.whiten.weight.copy_(filters)
            self.whiten.bias.zero_()
        self.whiten.weight.requires_grad_(False)
        self.blocks = nn.Sequential(
            conv_block(24, 48),
            conv_block(48, 96),
            conv_block(96, 128),
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        x = self.blocks(x)
        return self.classifier(x.amax(dim=(2, 3)))