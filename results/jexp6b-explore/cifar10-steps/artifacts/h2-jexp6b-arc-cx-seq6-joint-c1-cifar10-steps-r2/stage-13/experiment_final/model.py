import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, inputs):
        pooled = self.downsample(inputs)
        refined = self.refine(F.gelu(pooled, approximate="tanh"))
        # The residual path carries the pooled features through the refinement.
        return F.gelu(refined + 0.5 * pooled, approximate="tanh")

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, kernel_size=2)
        self.whitening.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 192),
        )
        self.classifier = nn.Linear(384, 10)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    @torch.no_grad()
    def initialize_whitening(self, images):
        """Fit regularized 2x2 patch whitening using the training subset."""
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu().double())
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = filters.to(device=images.device, dtype=images.dtype)
        filters = torch.cat((filters, -filters), dim=0)
        self.whitening.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whitening.bias.copy_(-(filters @ mean))

    def forward(self, images):
        stem = F.gelu(self.whitening(images), approximate="tanh")
        features = self.features(stem)
        pooled = torch.cat(
            (features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1
        )
        return self.classifier(pooled)