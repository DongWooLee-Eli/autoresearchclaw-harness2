"""Small CIFAR-10 classifier with a train-split patch whitening stem."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels, momentum=0.2)
        nn.init.constant_(self.norm2.weight, 0.5)

    def forward(self, x):
        x = self.norm1(F.max_pool2d(self.downsample(x), 2))
        return F.gelu(x + self.norm2(self.refine(F.gelu(x))))

def spatial_readout(grid):
    # Keep the fine grid and give shared regional cues their own coefficients.
    fine = grid.flatten(1)
    fine = F.layer_norm(fine, (fine.size(1),)).reshape_as(grid)
    regions = F.avg_pool2d(fine, 2).flatten(1)
    global_mean = fine.mean(dim=(2, 3))
    return torch.cat((fine.flatten(1), 0.85 * regions, 1.5 * global_mean), dim=1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.groups = nn.ModuleList([
            ConvGroup(24, 48),
            ConvGroup(48, 96),
            ConvGroup(96, 128),
        ])
        whitening_features = 24 * (16 + 4)
        learned_features = (48 + 96 + 128) * 4
        self.classifier = nn.Linear(whitening_features + learned_features, 10)
        with torch.no_grad():
            self.classifier.weight.mul_(0.25)
            self.classifier.bias.zero_()

        self.context = nn.Conv2d(3, 48, 5, padding=2, padding_mode="reflect")
        self.context.requires_grad_(False)
        self.context_classifier = nn.Linear(48 * (16 + 4 + 1), 10, bias=False)
        nn.init.zeros_(self.context_classifier.weight)
        self.context_fusion = nn.Conv2d(48, 24, 1, bias=False)
        nn.init.zeros_(self.context_fusion.weight)
        self.texture_classifier = nn.Linear(48 * (16 + 4 + 1), 10, bias=False)
        nn.init.zeros_(self.texture_classifier.weight)

    @torch.no_grad()
    def init_whitening(self, images):
        # Use all training images and interleave four spatial sampling offsets.
        patches = torch.cat([
            F.unfold(images[offset::4, :, row:, col:], kernel_size=2, stride=3)
            .transpose(1, 2).reshape(-1, 12)
            for offset, (row, col) in enumerate(((0, 0), (1, 1), (0, 1), (1, 0)))
        ])
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

        # Fit a wider patch basis using only unlabeled training patches.
        context_patches = F.unfold(images, kernel_size=5, stride=6)
        context_patches = context_patches.transpose(1, 2).reshape(-1, 75)
        context_mean = context_patches.mean(dim=0)
        context_patches.sub_(context_mean)
        covariance = context_patches.T @ context_patches / len(context_patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors[:, -24:].T * (values[-24:].clamp_min(0) + 0.02).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.context.weight.copy_(filters.reshape_as(self.context.weight))
        self.context.bias.copy_(-(filters @ context_mean))

    def forward(self, x):
        context_map = F.gelu(self.context(x))
        local_mean = F.avg_pool2d(context_map, 8)
        context = spatial_readout(local_mean)
        # Local response variation carries texture information alongside the mean.
        local_energy = F.avg_pool2d(context_map.float().square(), 8)
        texture = (local_energy - local_mean.float().square()).clamp_min(0).add(0.001)
        texture = spatial_readout(texture.sqrt())
        texture_logits = self.texture_classifier(texture)
        x = F.gelu(self.whiten(F.pad(x, (0, 1, 0, 1), mode="reflect")))
        # Keep local mean and peak responses from the fixed whitening filters.
        mean = F.avg_pool2d(x, 8).flatten(1)
        peak = F.max_pool2d(x, 16).flatten(1)
        fixed = torch.cat((F.layer_norm(mean, (mean.size(1),)),
                           F.layer_norm(peak, (peak.size(1),))), dim=1)
        pooled = [0.5 * fixed]
        # Inject the wider spatial context after forming the original fixed readout.
        x = x + self.context_fusion(context_map)
        for group, window in zip(self.groups, (8, 4, 2)):
            x = group(x)
            features = F.avg_pool2d(x, window).flatten(1)
            pooled.append(F.layer_norm(features, (features.size(1),)))
        logits = self.classifier(torch.cat(pooled, dim=1))
        return logits + 0.35 * (self.context_classifier(context) + texture_logits)