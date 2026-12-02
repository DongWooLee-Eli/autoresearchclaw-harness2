"""CIFAR-10 classifier with patch whitening at three image scales."""
import torch
from torch import nn
from torch.nn import functional as F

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

def coarse_projection(out_channels):
    projection = nn.Sequential(
        nn.GELU(),
        nn.BatchNorm2d(54, momentum=0.15),
        nn.Conv2d(54, out_channels, 1, bias=False),
    )
    nn.init.zeros_(projection[-1].weight)
    return projection

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3, padding=1, padding_mode="replicate")
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_block(54, 64),
            conv_block(64, 128),
            conv_block(128, 192),
        )
        self.classifier = nn.Linear(384, 10)
        self.spatial_classifier = nn.Linear(4 * (128 + 192), 10, bias=False)
        nn.init.normal_(self.spatial_classifier.weight, std=0.01)
        self.half_projection = coarse_projection(64)
        self.quarter_projection = coarse_projection(128)

    @torch.no_grad()
    def initialize_stem(self, train_images):
        patches = (
            train_images.unfold(2, 3, 3).unfold(3, 3, 3)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(-1, 27)
        )
        patch_mean = patches.mean(dim=0)
        patches = patches - patch_mean
        covariance = (patches.T @ patches) / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.stem.weight.copy_(torch.cat((filters, -filters)))
        self.stem.bias.copy_(-(self.stem.weight.flatten(1) @ patch_mean))

    def forward(self, x):
        half = F.avg_pool2d(x, kernel_size=2)
        quarter = F.avg_pool2d(half, kernel_size=2)
        x = self.features[1](self.features[0](self.stem(x)))
        x = x + self.half_projection(self.stem(half))
        middle = self.features[2](x) + self.quarter_projection(self.stem(quarter))
        x = self.features[3](middle)
        mean = x.mean(dim=(2, 3))
        pooled = torch.cat((mean, x.amax(dim=(2, 3))), dim=1)

        middle_grid = F.adaptive_avg_pool2d(middle, 2)
        final_grid = F.adaptive_avg_pool2d(x, 2) - mean[:, :, None, None]
        spatial = torch.cat((middle_grid.flatten(1), final_grid.flatten(1)), dim=1)
        return self.classifier(pooled) + 0.5 * self.spatial_classifier(spatial)