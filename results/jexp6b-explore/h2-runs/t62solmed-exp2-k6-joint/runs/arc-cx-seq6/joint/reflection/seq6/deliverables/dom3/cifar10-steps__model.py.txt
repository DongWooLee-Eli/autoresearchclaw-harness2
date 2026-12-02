"""Compact CIFAR-10 classifier with fixed whitening filters and a learned stem bias."""
import torch
from torch import nn
from torch.nn import functional as F

def conv_stage(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        patches = F.unfold(train_images, kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.register_buffer("patch_weight", filters.reshape(24, 3, 2, 2))
        self.patch_bias = nn.Parameter(-(filters @ mean))

        self.features = nn.Sequential(
            conv_stage(24, 48),
            conv_stage(48, 64),
            conv_stage(64, 96),
        )
        self.head = nn.Linear(96 * 4, 10)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.patch_weight, self.patch_bias, padding=1))
        x = self.features(x)
        return self.head(F.avg_pool2d(x, 2).flatten(1))