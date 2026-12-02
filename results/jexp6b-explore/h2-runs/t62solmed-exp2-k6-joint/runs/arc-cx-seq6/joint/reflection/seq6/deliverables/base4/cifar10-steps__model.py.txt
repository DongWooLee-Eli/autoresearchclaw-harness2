"""Whitened residual classifier with a wider multiscale feature extractor."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def convolution(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            convolution(in_channels, out_channels),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        self.refine = nn.Sequential(
            convolution(out_channels, out_channels),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, images):
        pooled = self.downsample(images)
        return F.gelu(pooled + self.refine(F.gelu(pooled)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, kernel_size=2)
        self.whitening.weight.requires_grad_(False)
        nn.init.zeros_(self.whitening.bias)

        early_channels, middle_channels, final_channels = 48, 128, 160
        self.stage1 = ConvGroup(24, early_channels)
        self.stage2 = ConvGroup(early_channels, middle_channels)
        self.stage3 = ConvGroup(middle_channels, final_channels)
        pooled_channels = 2 * middle_channels + 5 * final_channels
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(pooled_channels, affine=False, momentum=0.15),
            nn.Linear(pooled_channels, 10),
        )

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = (patches.T @ patches) / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        scales = (eigenvalues.clamp_min(0) + 0.01).rsqrt()
        filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
        self.whitening.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, images):
        padded = F.pad(images, (0, 1, 0, 1), mode="reflect")
        stem = F.gelu(self.whitening(padded))
        middle = self.stage2(self.stage1(stem))
        final = self.stage3(middle)
        pooled = torch.cat(
            (
                middle.mean(dim=(2, 3)),
                middle.amax(dim=(2, 3)),
                final.amax(dim=(2, 3)),
                F.avg_pool2d(final, kernel_size=2).flatten(1),
            ),
            dim=1,
        )
        return self.classifier(pooled)