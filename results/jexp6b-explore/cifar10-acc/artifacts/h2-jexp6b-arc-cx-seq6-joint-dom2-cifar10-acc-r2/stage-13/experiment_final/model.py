"""CIFAR-10 classifier with a data-initialized patch stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.project(x)
        x = F.max_pool2d(x, 2, ceil_mode=True)
        x = F.gelu(self.norm(x))
        return F.gelu(x + self.refine_norm(self.refine(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.requires_grad_(False)
        self.stage1 = ConvStage(24, 64)
        self.stage2 = ConvStage(64, 128)
        self.stage3 = ConvStage(128, 192)
        self.classifier = nn.Linear(128 + 2 * 192, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        values, directions = torch.linalg.eigh(covariance)
        filters = directions.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)
        self.whiten.weight.copy_(filters)

    def forward(self, x):
        x = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(x)
        deep = self.stage3(middle)
        features = torch.cat(
            (middle.mean(dim=(2, 3)), deep.mean(dim=(2, 3)), deep.amax(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(features)