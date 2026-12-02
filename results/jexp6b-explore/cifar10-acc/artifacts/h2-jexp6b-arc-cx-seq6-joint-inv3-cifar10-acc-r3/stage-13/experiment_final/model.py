"""Compact convolutional classifier for 32 by 32 RGB images."""
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2) if downsample else nn.Identity(),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.stage1 = ConvBlock(24, 64)
        self.stage2 = ConvBlock(64, 128)
        self.stage3 = ConvBlock(128, 256, downsample=False)
        self.classifier = nn.Linear(128 + 2 * 256, 10)

    @torch.no_grad()
    def init_whitening(self, images):
        columns = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = columns.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / patches.size(0)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x):
        x = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(x)
        final = self.stage3(middle)
        pooled = torch.cat(
            (middle.mean(dim=(2, 3)), final.mean(dim=(2, 3)), final.amax(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(pooled)