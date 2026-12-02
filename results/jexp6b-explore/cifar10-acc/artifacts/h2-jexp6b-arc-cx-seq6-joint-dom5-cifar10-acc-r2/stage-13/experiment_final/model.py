"""A convolutional CIFAR-10 classifier with a training-set whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ResidualStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        nn.init.zeros_(self.stem.bias)
        self.features = nn.Sequential(
            ResidualStage(24, 64),
            ResidualStage(64, 128),
            ResidualStage(128, 256),
        )
        self.classifier = nn.Linear(512, 10)
        self.texture_classifier = nn.Linear(128, 10, bias=False)
        self.layout_classifier = nn.Linear(4 * 256, 10, bias=False)
        nn.init.zeros_(self.texture_classifier.weight)
        nn.init.zeros_(self.layout_classifier.weight)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images[::4], kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        self.stem.weight.copy_(torch.cat((filters, -filters)).reshape(24, 3, 2, 2))

    def forward(self, x, return_embedding=False):
        # Complete the 32x32 stem grid so each pooling stage covers the full image.
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = self.features[0](F.gelu(self.stem(x)))
        middle = self.features[1](x)
        x = self.features[2](middle)

        mean = x.mean(dim=(2, 3))
        pooled = torch.cat((mean, x.amax(dim=(2, 3))), dim=1)
        quadrants = F.avg_pool2d(x, kernel_size=2)
        layout = (quadrants - mean[:, :, None, None]).flatten(1)
        texture = middle.mean(dim=(2, 3))
        logits = (
            self.classifier(pooled)
            + self.texture_classifier(texture)
            + self.layout_classifier(layout)
        )
        if return_embedding:
            return logits, mean
        return logits