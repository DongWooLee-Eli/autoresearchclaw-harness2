"""CIFAR-10 residual classifier with two scales of whitened patch features."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels, pool=True, kernel_size=3):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.MaxPool2d(2) if pool else nn.Identity(),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )

    def forward(self, x):
        x = self.project(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 216, 6, stride=2, padding=2, bias=False)
        self.whiten.requires_grad_(False)
        self.context = nn.Conv2d(3, 96, 8, stride=2, padding=3, bias=False)
        self.context.requires_grad_(False)
        stem_channels = self.whiten.out_channels + self.context.out_channels
        self.features = nn.ModuleList(
            (
                ConvGroup(stem_channels, 96, pool=False, kernel_size=5),
                ConvGroup(96, 128),
                ConvGroup(128, 192),
            )
        )
        self.classifier = nn.Linear(4 * (96 + 128 + 192) + 192, 10)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        self.stem_classifier = nn.Linear(stem_channels * 4 * 4, 10, bias=False)
        nn.init.zeros_(self.stem_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        for layer in (self.whiten, self.context):
            self.fit_patch_filters(layer, images)

    @staticmethod
    def fit_patch_filters(layer, images):
        patches = F.unfold(
            images.float(), kernel_size=layer.kernel_size, stride=layer.stride
        )
        patch_dim = patches.size(1)
        patches = patches.transpose(1, 2).reshape(-1, patch_dim)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        components = layer.out_channels // 2
        scales = (values[-components:].clamp_min(0) + 0.02).rsqrt()
        filters = vectors[:, -components:].T * scales[:, None]
        layer.weight.copy_(torch.cat((filters, -filters)).reshape_as(layer.weight))

    def forward(self, x):
        x = F.gelu(torch.cat((self.whiten(x), self.context(x)), dim=1))
        stem_descriptor = F.adaptive_avg_pool2d(x, (4, 4)).flatten(1)
        stem_descriptor = F.layer_norm(stem_descriptor, (stem_descriptor.size(1),))

        descriptors = []
        for group in self.features:
            x = group(x)
            pooled = F.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
            descriptors.append(F.layer_norm(pooled, (pooled.size(1),)))
        strongest = x.amax(dim=(2, 3))
        descriptors.append(F.layer_norm(strongest, (strongest.size(1),)))
        residual_logits = self.classifier(torch.cat(descriptors, dim=1))
        return 0.5 * residual_logits + 0.15 * self.stem_classifier(stem_descriptor)