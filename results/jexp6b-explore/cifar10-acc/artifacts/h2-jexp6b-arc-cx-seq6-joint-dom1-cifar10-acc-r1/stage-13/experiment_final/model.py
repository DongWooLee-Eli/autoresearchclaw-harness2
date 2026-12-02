import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.transition = nn.Sequential(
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
        nn.init.constant_(self.residual[-1].weight, 0.1)

    def forward(self, x):
        x = self.transition(x)
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2)
        self.whitening.weight.requires_grad_(False)
        self.features = nn.Sequential(
            Stage(24, 192),
            Stage(192, 384),
            Stage(384, 768),
        )
        self.classifier = nn.Linear(768, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        center = patches.mean(dim=0)
        patches -= center
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        scales = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
        filters = eigenvectors.T * scales[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whitening.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whitening.bias.copy_(-(filters @ center))

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = F.gelu(self.whitening(x))
        x = self.features(x)
        return self.classifier(x.mean(dim=(2, 3))) * math.sqrt(2)