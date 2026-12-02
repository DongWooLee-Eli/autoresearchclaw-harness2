"""Residual CIFAR-10 classifier with fine and coarse patch-whitening stems."""

import torch
from torch import nn
from torch.nn import functional as F

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, images):
        features = self.project(images)
        return F.gelu(features + self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, kernel_size=3, padding=1)
        self.coarse_whiten = nn.Conv2d(3, 54, kernel_size=3, padding=1)
        self.whiten.requires_grad_(False)
        self.coarse_whiten.requires_grad_(False)
        widths = (48, 96, 192)
        self.stages = nn.ModuleList((
            ConvGroup(self.whiten.out_channels, widths[0]),
            ConvGroup(widths[0] + self.coarse_whiten.out_channels, widths[1]),
            ConvGroup(widths[1], widths[2]),
        ))
        self.readout_norms = nn.ModuleList(
            nn.LayerNorm(5 * width, elementwise_affine=False) for width in widths
        )
        stem_dim = 16 * self.whiten.out_channels
        self.stem_norm = nn.LayerNorm(stem_dim, elementwise_affine=False)
        self.coarse_norm = nn.LayerNorm(stem_dim, elementwise_affine=False)
        self.classifier = nn.Linear(2 * stem_dim + 5 * sum(widths), 10)

        patch_dim = self.whiten.out_channels // 2
        rows, cols = torch.triu_indices(patch_dim, patch_dim)
        self.register_buffer("cov_rows", rows, persistent=False)
        self.register_buffer("cov_cols", cols, persistent=False)
        self.texture_norm = nn.LayerNorm(rows.numel(), elementwise_affine=False)
        self.texture_classifier = nn.Linear(2 * rows.numel(), 10, bias=False)
        self.regional_classifier = nn.Linear(8 * rows.numel(), 10, bias=False)
        nn.init.zeros_(self.texture_classifier.weight)
        nn.init.zeros_(self.regional_classifier.weight)

    @torch.no_grad()
    def initialize_whitening(self, images):
        self._fit_whitening(self.whiten, images)
        self._fit_whitening(self.coarse_whiten, F.avg_pool2d(images, 2))

    @staticmethod
    def _fit_whitening(layer, images):
        patches = F.unfold(images.float(), kernel_size=layer.kernel_size, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, patches.size(1)).cpu()
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / centered.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.001).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        layer.weight.copy_(filters.reshape_as(layer.weight))
        layer.bias.copy_(-(filters @ mean))

    def normalize_covariance(self, entries):
        entries = entries.float()
        return self.texture_norm(entries / (entries.abs() + 0.01).sqrt())

    def texture_descriptors(self, responses):
        # Use one sign of each whitening filter. The second half is redundant.
        channels = self.whiten.out_channels // 2
        batch, _, height, width = responses.shape
        patches = responses[:, :channels].float()
        patches = patches - patches.mean(dim=(2, 3), keepdim=True)

        # Split each spatial axis in half and move the two quadrant axes first.
        quadrants = patches.reshape(batch, channels, 2, height // 2, 2, width // 2)
        quadrants = quadrants.permute(0, 2, 4, 1, 3, 5)
        quadrants = quadrants.reshape(batch * 4, channels, -1)
        covariance = torch.bmm(quadrants, quadrants.transpose(1, 2)) / quadrants.size(2)
        entries = covariance[:, self.cov_rows, self.cov_cols].float().reshape(batch, 4, -1)
        global_entries = entries.mean(dim=1, keepdim=True)
        global_texture = self.normalize_covariance(global_entries.squeeze(1))
        regional_texture = self.normalize_covariance(entries - global_entries).flatten(1)
        return global_texture, regional_texture

    def forward(self, images):
        fine_response = self.whiten(images)
        coarse_response = self.coarse_whiten(F.avg_pool2d(images, 2))
        fine_texture, fine_regions = self.texture_descriptors(fine_response)
        coarse_texture, coarse_regions = self.texture_descriptors(coarse_response)
        features = F.gelu(fine_response)
        coarse = F.gelu(coarse_response)
        stem = F.avg_pool2d(features, 8).flatten(1)
        coarse_stem = F.avg_pool2d(coarse, 4).flatten(1)
        descriptors = [0.5 * self.stem_norm(stem), 0.5 * self.coarse_norm(coarse_stem)]
        for index, (stage, normalize) in enumerate(zip(self.stages, self.readout_norms)):
            if index == 1:
                features = torch.cat((features, coarse), dim=1)
            features = stage(features)
            quadrants = F.avg_pool2d(features, features.size(-1) // 2).flatten(1)
            strongest = features.amax(dim=(2, 3))
            descriptors.append(normalize(torch.cat((quadrants, strongest), dim=1)))
        spatial_logits = self.classifier(torch.cat(descriptors, dim=1))
        texture_logits = self.texture_classifier(torch.cat((fine_texture, coarse_texture), dim=1))
        regional_logits = self.regional_classifier(torch.cat((fine_regions, coarse_regions), dim=1))
        return spatial_logits + 0.5 * texture_logits + 0.2 * regional_logits