"""CNN with two patch-whitening scales and a direct texture readout."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(self.refine(features) + features)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=False)
        self.stem.weight.requires_grad_(False)
        self.wide_stem = nn.Conv2d(3, 32, 4, padding=1, bias=False)
        self.wide_stem.weight.requires_grad_(False)
        self.stage1 = ConvStage(56, 64)
        self.stage2 = ConvStage(64, 128)
        self.stage3 = ConvStage(128, 256)
        self.classifier = nn.Linear(4 * (64 + 128) + 256, 10)
        self.texture_classifier = nn.Linear(2 * 56 * 3 * 3, 10, bias=False)
        nn.init.zeros_(self.texture_classifier.weight)

    @torch.no_grad()
    def initialize_whitening(self, images):
        for stem in (self.stem, self.wide_stem):
            size = stem.kernel_size[0]
            components = stem.out_channels // 2
            patches = F.unfold(images.float(), kernel_size=size).transpose(1, 2)
            patches = patches.reshape(-1, 3 * size * size).cpu()
            patches -= patches.mean(dim=0)
            covariance = patches.T @ patches / patches.size(0)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            # Keep the highest-variance directions when the stem is compressed.
            scales = (eigenvalues[-components:].clamp_min(0) + 5e-3).rsqrt()
            filters = eigenvectors[:, -components:].T * scales[:, None]
            filters = filters.reshape(components, 3, size, size)
            stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, images, return_features=False):
        local = F.gelu(self.stem(images))
        wide = F.gelu(self.wide_stem(images)) * 0.7
        patches = torch.cat((local, wide), dim=1)
        first = self.stage1(patches)
        second = self.stage2(first)
        third = self.stage3(second)
        features = (
            F.adaptive_avg_pool2d(first, 2).flatten(1),
            F.adaptive_avg_pool2d(second, 2).flatten(1),
            F.adaptive_max_pool2d(third, 1).flatten(1),
        )
        # Give the pooled stages comparable feature scales at initialization.
        normalized = [F.layer_norm(x, (x.size(1),)) for x in features]
        embedding = torch.cat(normalized, dim=1)

        # Local means and standard deviations describe patch responses
        # while retaining the coarse location of each texture.
        patches = patches.float()
        mean = F.adaptive_avg_pool2d(patches, 3)
        second_moment = F.adaptive_avg_pool2d(patches.square(), 3)
        deviation = ((second_moment - mean.square()).clamp_min(0) + 1e-5).sqrt()
        texture = torch.cat((mean.flatten(1), deviation.flatten(1)), dim=1)
        texture = F.layer_norm(texture, (texture.size(1),))
        logits = self.classifier(embedding) + 0.5 * self.texture_classifier(texture)
        return (logits, embedding) if return_features else logits