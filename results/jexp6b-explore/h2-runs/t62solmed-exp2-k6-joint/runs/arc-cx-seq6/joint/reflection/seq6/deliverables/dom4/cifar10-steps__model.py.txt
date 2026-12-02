"""Multi-scale CIFAR-10 classifier with a fixed patch-whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels, pool):
    layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    layers.extend([nn.GroupNorm(8, out_channels), nn.GELU()])
    return nn.Sequential(*layers)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.whiten.requires_grad_(False)
        self.stage1 = conv_block(24, 64, pool=True)
        self.stage2 = conv_block(64, 112, pool=True)
        self.stage3 = conv_block(112, 160, pool=True)
        self.refine = conv_block(160, 160, pool=False)
        self.classifier = nn.Linear(4 * (64 + 112 + 160), 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.shape[0] - 1)
        variance, basis = torch.linalg.eigh(covariance)
        filters = basis.T * variance.clamp_min(0.03).rsqrt()[:, None]
        filters = filters.view(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def encode(self, x):
        fine = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        coarse = 0.5 * (coarse + self.refine(coarse))
        features = torch.cat(
            (F.avg_pool2d(fine, 8), F.avg_pool2d(middle, 4), F.avg_pool2d(coarse, 2)),
            dim=1,
        )
        return features.flatten(1)

    def forward(self, x):
        return self.classifier(self.encode(x))