"""Whitened CIFAR-10 CNN with a multiscale spatial readout."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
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
        patch_size = 3
        whiten_channels = 2 * 3 * patch_size ** 2
        self.whiten = nn.Conv2d(3, whiten_channels, patch_size)
        self.whiten.weight.requires_grad_(False)
        self.blocks = nn.ModuleList([
            ConvBlock(whiten_channels, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 192),
        ])
        self.classifier = nn.Linear(192, 10)
        self.spatial_norm = nn.LayerNorm(4 * (48 + 96), elementwise_affine=False)
        self.spatial_classifier = nn.Linear(4 * (48 + 96), 10, bias=False)
        nn.init.zeros_(self.spatial_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        # Match Conv2d's channel and kernel ordering when flattening patches.
        patches = F.unfold(images.contiguous(), kernel_size=self.whiten.kernel_size, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, self.whiten.weight[0].numel())
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        basis = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.002).sqrt()[:, None]
        filters = torch.cat((basis, -basis), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = F.gelu(self.whiten(x))
        shallow = self.blocks[0](x)
        middle = self.blocks[1](shallow)
        deep = self.blocks[2](middle)
        global_features = 0.5 * (deep.amax(dim=(2, 3)) + deep.mean(dim=(2, 3)))
        spatial_features = torch.cat(
            (F.adaptive_avg_pool2d(shallow, 2).flatten(1),
             F.adaptive_avg_pool2d(middle, 2).flatten(1)),
            dim=1,
        )
        spatial_logits = self.spatial_classifier(self.spatial_norm(spatial_features))
        return self.classifier(global_features) + 0.5 * spatial_logits