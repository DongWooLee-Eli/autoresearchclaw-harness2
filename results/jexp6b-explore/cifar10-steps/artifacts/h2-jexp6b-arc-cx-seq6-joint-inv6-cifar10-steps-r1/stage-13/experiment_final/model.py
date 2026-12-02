"""A compact CIFAR-10 CNN with a training-derived whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2, ceil_mode=True),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            conv_block(24, 48),
            conv_block(48, 96),
            conv_block(96, 128),
        )
        self.classifier = nn.Linear(5 * 128, 10)

    @torch.no_grad()
    def initialize_whitening(self, train_images):
        patches = F.unfold(train_images, kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(0)
        patches = patches - mean
        covariance = (patches.T @ patches) / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.02).rsqrt()[:, None]
        filters = torch.cat((filters, -filters)).to(mean.device)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        spatial = F.avg_pool2d(x, 2).flatten(1)
        peaks = x.amax(dim=(2, 3))
        return self.classifier(torch.cat((spatial, peaks), dim=1))