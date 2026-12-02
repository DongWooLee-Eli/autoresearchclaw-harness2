"""CIFAR-10 classifier with patch whitening and multiscale spatial pooling."""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_group(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("whitening_weight", torch.zeros(24, 3, 2, 2))
        self.register_buffer("whitening_bias", torch.zeros(24))
        self.features = nn.Sequential(
            conv_group(24, 64),
            conv_group(64, 128),
            conv_group(128, 192),
        )
        channels = 64 + 128 + 192
        self.classifier = nn.Linear(channels, 10)
        self.spatial_classifier = nn.Linear(4 * channels, 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:512].float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / (centered.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whitening_weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whitening_bias.copy_(-(filters @ mean))

    def forward(self, images):
        images = F.pad(images, (0, 1, 0, 1), mode="replicate")
        features = F.gelu(F.conv2d(images, self.whitening_weight, self.whitening_bias))
        global_descriptors = []
        spatial_descriptors = []

        for group in self.features:
            features = group(features)
            mean = features.mean(dim=(2, 3), keepdim=True)
            # Average the strongest responses to spread gradients across locations.
            strongest = features.flatten(2).topk(4, dim=2, sorted=False).values
            pooled = strongest.mean(dim=2) + mean.flatten(1)
            global_descriptors.append(F.layer_norm(pooled, (pooled.shape[1],)))

            quadrants = F.adaptive_avg_pool2d(features, (2, 2))
            centered = (quadrants - mean).flatten(1)
            spatial_descriptors.append(F.layer_norm(centered, (centered.shape[1],)))

        global_logits = self.classifier(torch.cat(global_descriptors, dim=1))
        spatial_logits = self.spatial_classifier(torch.cat(spatial_descriptors, dim=1))
        return global_logits + 0.25 * spatial_logits