"""CNN with whitening filters at two patch sizes."""
import torch
from torch import nn
from torch.nn import functional as F

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten_small = nn.Conv2d(3, 24, 2)
        self.whiten_large = nn.Conv2d(3, 54, 3)
        self.whiten_small.weight.requires_grad_(False)
        self.whiten_large.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_block(78, 96),
            conv_block(96, 160),
            conv_block(160, 256),
        )
        self.classifier = nn.Linear(256, 10, bias=False)

    @torch.no_grad()
    def initialize_whitening(self, images):
        for stem, epsilon in ((self.whiten_small, 5e-3), (self.whiten_large, 1e-2)):
            size = stem.kernel_size[0]
            patches = images.unfold(2, size, 4).unfold(3, size, 4)
            patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3 * size**2)
            mean = patches.mean(dim=0)
            centered = patches - mean
            covariance = centered.T @ centered / len(centered)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            scale = eigenvalues.clamp_min(0).add(epsilon).rsqrt()
            filters = eigenvectors.T * scale[:, None]
            filters = torch.cat((filters, -filters), dim=0)
            stem.weight.copy_(filters.reshape_as(stem.weight))
            stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        small = self.whiten_small(x)
        # Align patch origins and retain the reference's 31-by-31 feature grid.
        large = self.whiten_large(F.pad(x, (0, 1, 0, 1), mode="reflect"))
        x = self.features(torch.cat((small, large), dim=1))
        pooled = x.amax(dim=(2, 3)) + x.mean(dim=(2, 3))
        return 0.35 * self.classifier(pooled)