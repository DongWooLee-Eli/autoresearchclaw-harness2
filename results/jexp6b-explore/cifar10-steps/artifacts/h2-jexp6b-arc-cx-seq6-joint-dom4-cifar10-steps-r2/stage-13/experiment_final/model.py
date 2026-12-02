"""A compact CIFAR-10 CNN with a training-fitted patch projection."""
import torch
from torch import nn
from torch.nn import functional as F

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2).requires_grad_(False)
        self.stage1 = Stage(24, 48)
        self.stage2 = Stage(48, 96)
        self.stage3 = Stage(96, 192)
        features = 48 * 16 + (96 + 192) * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Linear(features, 10),
        )

        patch_features = 2 * 24 * 4 * 4
        self.patch_classifier = nn.Linear(patch_features, 10, bias=False)
        nn.init.zeros_(self.patch_classifier.weight)
        self.register_buffer("patch_mean", torch.zeros(patch_features))
        self.register_buffer("patch_transform", torch.eye(patch_features))
        self.texture_classifier = nn.Sequential(
            nn.LayerNorm(2 * patch_features, elementwise_affine=False),
            nn.Linear(2 * patch_features, 128),
            nn.GELU(),
            nn.Linear(128, 10, bias=False),
        )
        nn.init.zeros_(self.texture_classifier[-1].weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, basis = torch.linalg.eigh(covariance)
        filters = basis.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

        descriptors = []
        for batch in images.split(128):
            fine = F.gelu(self.whiten(batch))
            coarse = F.gelu(self.whiten(F.avg_pool2d(batch, 2)))
            descriptors.append(self.patch_descriptors(fine, coarse))
        features = torch.cat(descriptors)
        features = F.layer_norm(features, (features.shape[-1],))
        self.patch_mean.copy_(features.mean(dim=0))
        centered = features - self.patch_mean
        covariance = centered.T @ centered / (len(features) - 1)
        eigenvalues, basis = torch.linalg.eigh(covariance)
        scales = (eigenvalues.clamp_min(0) + 0.25).pow(-0.25)
        self.patch_transform.copy_((basis * scales) @ basis.T)

    @staticmethod
    def patch_descriptors(fine, coarse):
        return torch.cat((
            F.adaptive_avg_pool2d(fine, 4).flatten(1),
            F.adaptive_avg_pool2d(coarse, 4).flatten(1),
        ), dim=1)

    def forward(self, x):
        patches = F.gelu(self.whiten(x))
        fine = self.stage1(patches)
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        features = torch.cat((
            F.adaptive_avg_pool2d(fine, 4).flatten(1),
            F.adaptive_avg_pool2d(middle, 2).flatten(1),
            F.adaptive_avg_pool2d(coarse, 2).flatten(1),
        ), dim=1)
        # A second patch scale captures lower-frequency structure.
        coarse_patches = F.gelu(self.whiten(F.avg_pool2d(x, 2)))
        patch_features = self.patch_descriptors(patches, coarse_patches)
        texture_energy = torch.cat((
            F.adaptive_avg_pool2d(patches.float().square(), 4).flatten(1),
            F.adaptive_avg_pool2d(coarse_patches.float().square(), 4).flatten(1),
        ), dim=1).add(1e-4).sqrt()
        texture_features = torch.cat((patch_features, texture_energy), dim=1)
        normalized = F.layer_norm(patch_features.float(), (patch_features.shape[-1],))
        # Fold the fixed transform into the linear head for a cheap forward pass.
        patch_weight = self.patch_classifier.weight @ self.patch_transform
        patch_logits = F.linear(normalized - self.patch_mean, patch_weight)
        texture_logits = self.texture_classifier(texture_features)
        return self.classifier(features) + 0.5 * (patch_logits + texture_logits)