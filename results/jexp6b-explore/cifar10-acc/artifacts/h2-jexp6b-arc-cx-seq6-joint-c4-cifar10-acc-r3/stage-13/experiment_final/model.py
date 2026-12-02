"""Multiscale residual classifier for CIFAR-10."""
import torch
from torch import nn

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(out_channels)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.25)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.norm(self.pool(self.project(x))))
        return self.act(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        early_channels, fine_channels, middle_channels, coarse_channels = (96, 192, 320, 512)
        self.stage1 = Stage(24, early_channels)
        self.stage2 = Stage(early_channels, fine_channels)
        self.stage3 = Stage(fine_channels, middle_channels)
        self.stage4 = Stage(middle_channels, coarse_channels)
        head_features = fine_channels + middle_channels + 4 * coarse_channels
        self.head = nn.Sequential(
            nn.LayerNorm(head_features),
            nn.Dropout(0.15),
            nn.Linear(head_features, 10, bias=False),
        )

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).to(images.device)
        self.stem.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.stage1(nn.functional.gelu(self.stem(x)))
        fine = self.stage2(x)
        middle = self.stage3(fine)
        coarse = self.stage4(middle)
        features = torch.cat(
            (fine.mean(dim=(2, 3)), middle.mean(dim=(2, 3)), coarse.flatten(1)),
            dim=1,
        )
        return self.head(features)