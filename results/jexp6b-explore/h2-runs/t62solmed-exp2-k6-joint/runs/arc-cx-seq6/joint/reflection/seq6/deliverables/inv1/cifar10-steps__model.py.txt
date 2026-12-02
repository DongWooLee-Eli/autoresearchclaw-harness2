"""Compact CIFAR-10 classifier with spatial pooling."""
import torch
from torch import nn
from torch.nn import functional as F

def feature_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            feature_block(3, 48),
            feature_block(48, 96),
            feature_block(96, 128),
        )
        self.classifier = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 10),
        )

    @torch.no_grad()
    def initialize_stem(self, train_images):
        """Initialize the first convolution with signed, regularized PCA filters."""
        stem = self.features[0][0]
        patches = F.unfold(train_images, kernel_size=stem.kernel_size, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, patches.shape[1])
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        count = stem.out_channels // 2
        scales = 0.2 * (eigenvalues[-count:].clamp_min(0) + 0.02).rsqrt()
        filters = eigenvectors[:, -count:].T * scales[:, None]
        stem.weight.copy_(torch.cat((filters, -filters)).reshape_as(stem.weight))

    def forward(self, images):
        return self.classifier(self.features(images))