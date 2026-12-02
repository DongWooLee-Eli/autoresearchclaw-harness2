"""A small CIFAR-10 CNN with a fixed patch-whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

@torch.no_grad()
def whitening_filters(images):
    """Estimate a regularized whitening transform using training images."""
    moments = torch.zeros(12, 12, device=images.device)
    total = torch.zeros(12, device=images.device)
    count = 0
    for batch in images.split(256):
        x = batch.permute(0, 3, 1, 2).float().mul_(2 / 255).sub_(1)
        patches = F.unfold(x.contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        moments.addmm_(patches.T, patches)
        total.add_(patches.sum(0))
        count += patches.size(0)

    mean = total / count
    values, vectors = torch.linalg.eigh((moments / count - mean.outer(mean)).cpu())
    filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
    filters = torch.cat((filters, -filters))
    bias = -(filters @ mean.cpu())
    return filters.reshape(24, 3, 2, 2), bias

def stage(in_channels, out_channels):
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
    def __init__(self, filters, bias):
        super().__init__()
        self.register_buffer("filters", filters)
        self.register_buffer("bias", bias)
        self.low = stage(24, 48)
        self.mid = stage(48, 96)
        self.high = stage(96, 128)
        self.head = nn.Linear(4 * 96 + 128, 10)
        with torch.no_grad():
            self.head.weight.mul_(0.5)
            self.head.bias.zero_()

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.filters, self.bias))
        x = self.low(x)
        middle = self.mid(x)
        deep = self.high(middle)
        spatial = F.adaptive_avg_pool2d(middle, 2).flatten(1)
        pooled = deep.amax(dim=(2, 3))
        return self.head(torch.cat((spatial, pooled), dim=1))