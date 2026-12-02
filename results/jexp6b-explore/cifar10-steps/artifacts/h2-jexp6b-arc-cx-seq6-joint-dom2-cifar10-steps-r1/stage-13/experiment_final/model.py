"""Compact CIFAR-10 classifier with a train-fitted patch stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

BN_MOMENTUM = 0.30

def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=False)
        self.stem.requires_grad_(False)
        self.stage1 = block(24, 48)
        self.stage2 = block(48, 96)
        self.stage3 = block(96, 128)
        self.refine = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128, momentum=BN_MOMENTUM),
            nn.GELU(),
        )
        self.head = nn.Linear(4 * 48 + 4 * 128 + 128, 10)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def fit_stem(self, images):
        patches = F.unfold(images.float().cpu(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        variance, directions = torch.linalg.eigh(covariance)
        filters = directions.T * (variance.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        self.stem.weight.copy_(filters)

    def forward(self, images):
        # Preserve the right and bottom zero padding of the original stem.
        early = self.stage1(F.gelu(self.stem(F.pad(images, (0, 1, 0, 1)))))
        deep = self.stage3(self.stage2(early))
        deep = deep + self.refine(deep)
        features = torch.cat(
            (
                F.avg_pool2d(early, 8).flatten(1),
                F.avg_pool2d(deep, 2).flatten(1),
                deep.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.head(features)