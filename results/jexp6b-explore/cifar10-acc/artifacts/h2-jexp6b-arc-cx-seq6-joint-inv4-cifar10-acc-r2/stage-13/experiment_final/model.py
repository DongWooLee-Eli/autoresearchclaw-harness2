"""Compact convolutional classifier with a train-set whitening stem."""
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.project = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.project_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        nn.init.constant_(self.project_norm.weight, 0.25)

    def forward(self, x):
        x = F.max_pool2d(self.conv(x), 2)
        x = F.gelu(self.norm(x))
        residual = F.gelu(self.refine_norm(self.refine(x)))
        return F.gelu(x + self.project_norm(self.project(residual)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        self.stem = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48, momentum=0.2),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(ConvBlock(48, 80), ConvBlock(80, 160))
        self.context_refine = nn.Sequential(
            nn.Conv2d(160, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160, momentum=0.2),
            nn.GELU(),
            nn.Conv2d(160, 160, 3, padding=1, bias=False),
            nn.BatchNorm2d(160, momentum=0.2),
        )
        nn.init.constant_(self.context_refine[-1].weight, 0.25)
        self.final_block = ConvBlock(160, 320)
        self.head = nn.Linear(480, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float().contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        mid = self.blocks(self.stem(F.gelu(self.whiten(x))))
        mid = F.gelu(mid + self.context_refine(mid))
        deep = self.final_block(mid)
        context = mid.mean(dim=(2, 3))
        pooled = deep.amax(dim=(2, 3)) + 0.5 * deep.mean(dim=(2, 3))
        return self.head(torch.cat((context, pooled), dim=1))