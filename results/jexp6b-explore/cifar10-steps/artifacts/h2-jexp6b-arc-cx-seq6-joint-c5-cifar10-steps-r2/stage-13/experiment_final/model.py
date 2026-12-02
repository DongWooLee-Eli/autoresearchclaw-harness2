"""Whitened CIFAR-10 CNN with intermediate and deep classification features."""

import torch
from torch import nn
from torch.nn import functional as F

class CNN(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        # Sample 3x3 patches from the training images to estimate covariance.
        patches = F.unfold(train_images[:2048].contiguous(), 3, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        self.register_buffer("whitening", torch.cat((filters, -filters)).reshape(54, 3, 3, 3))

        self.intermediate = nn.Sequential(
            nn.Conv2d(54, 64, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(64, momentum=0.3),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(128, momentum=0.3),
            nn.GELU(),
        )
        self.deep = nn.Sequential(
            nn.Conv2d(128, 192, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(192, momentum=0.3),
            nn.GELU(),
            nn.Conv2d(192, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192, momentum=0.3),
            nn.GELU(),
        )
        self.classifier = nn.Linear(192, 10)
        self.spatial_classifier = nn.Linear(128 * 4, 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)

    def forward(self, x):
        intermediate = self.intermediate(F.gelu(F.conv2d(x, self.whitening, padding=1)))
        spatial = F.avg_pool2d(intermediate, kernel_size=4).flatten(1)
        deep = self.deep(intermediate)
        pooled = 0.5 * (deep.amax(dim=(2, 3)) + deep.mean(dim=(2, 3)))
        return self.classifier(pooled) + 0.5 * self.spatial_classifier(spatial)