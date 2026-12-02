"""Small convolutional classifier with a data-initialized patch stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.down_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)

    def forward(self, images):
        residual = self.down_norm(F.max_pool2d(self.down(images), 2))
        refined = self.refine_norm(self.refine(F.gelu(residual)))
        return F.gelu(refined + 0.5 * residual)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.requires_grad_(False)
        self.first = ConvGroup(24, 48)
        self.middle = ConvGroup(48, 96)
        self.last = ConvGroup(96, 128)
        self.classifier = nn.Linear(2 * (96 + 128), 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images[:1024].float(), kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, images):
        first = self.first(F.gelu(self.stem(images)))
        middle = self.middle(first)
        last = self.last(middle)
        pooled = torch.cat(
            (
                middle.amax(dim=(2, 3)),
                middle.mean(dim=(2, 3)),
                last.amax(dim=(2, 3)),
                last.mean(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(pooled).float()