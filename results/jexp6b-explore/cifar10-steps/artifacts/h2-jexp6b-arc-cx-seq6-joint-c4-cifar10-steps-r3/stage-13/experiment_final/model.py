"""CIFAR-10 classifier with a training-set patch whitening stem."""
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(features + self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=False)
        self.stem.requires_grad_(False)
        widths = (48, 96, 128)
        self.features = nn.ModuleList(
            ConvBlock(input_width, width)
            for input_width, width in zip((24, *widths), widths)
        )
        self.classifier = nn.Linear(4 * sum(widths) + widths[-1], 10)

    @torch.no_grad()
    def init_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        whitening = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.02).rsqrt()[:, None]
        filters = torch.cat((whitening, -whitening), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))

    def forward(self, images):
        features = F.gelu(self.stem(images))
        pooled = []
        for block in self.features:
            features = block(features)
            pooled.append(F.adaptive_avg_pool2d(features, 2).flatten(1))
        pooled.append(features.amax(dim=(2, 3)))
        return self.classifier(torch.cat(pooled, dim=1))