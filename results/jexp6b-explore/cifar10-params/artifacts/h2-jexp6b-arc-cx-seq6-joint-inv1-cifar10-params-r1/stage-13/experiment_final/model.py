"""Compact CIFAR-10 classifier with a spatially pooled readout."""
import torch
import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

class UnitSumPool(nn.Module):
    def __init__(self, first_three):
        super().__init__()
        self.weights = nn.Parameter(first_three.clone())

    def forward(self, x):
        quadrants = x.flatten(2)
        anchor = quadrants[..., 3]
        return anchor + ((quadrants[..., :3] - anchor.unsqueeze(-1)) * self.weights).sum(-1)

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1,
            groups=in_channels, bias=False,
        ),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.middle = nn.Sequential(
            separable_conv(12, 16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            separable_conv(16, 20),
            nn.SiLU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(20, 20, 3, padding=1, groups=20, bias=False),
            nn.Conv2d(20, 5, 1, bias=False),
            nn.Conv2d(5, 20, 1, bias=False),
            nn.BatchNorm2d(20),
        )
        spatial_pool = nn.Conv2d(20, 20, 2, groups=20, bias=False)
        nn.init.constant_(spatial_pool.weight, 0.25)
        self.readout = nn.Sequential(
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),
            spatial_pool,
            nn.Flatten(),
            nn.Linear(20, 10),
        )

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for block, conv_index in (
            (self.stem, 0),
            (self.middle[0], 1),
            (self.middle[3], 1),
            (self.refine, 2),
        ):
            bn_index = conv_index + 1
            block[conv_index] = fuse_conv_bn_eval(block[conv_index], block[bn_index])
            block[bn_index] = nn.Identity()

        classifier = self.readout[-1]
        relative = nn.Linear(
            20, 9, device=classifier.weight.device, dtype=classifier.weight.dtype,
        )
        relative_weight = classifier.weight[:-1] - classifier.weight[-1]

        # Store three coefficients per channel and absorb the sum into the classifier.
        pool_weights = self.readout[2].weight.flatten(1)
        scale = pool_weights.sum(dim=1)
        # Keep the original kernels if normalization would amplify rounding.
        if (scale.abs() >= 0.125 * pool_weights.abs().sum(dim=1).clamp_min(1e-6)).all():
            self.readout[2] = UnitSumPool(pool_weights[:, :3] / scale[:, None])
            relative_weight = relative_weight * scale

        relative.weight.copy_(relative_weight)
        relative.bias.copy_(classifier.bias[:-1] - classifier.bias[-1])
        self.readout[-1] = nn.Sequential(relative, nn.ConstantPad1d((0, 1), 0.0))

    def forward(self, x):
        x = self.middle(self.stem(x))
        return self.readout(x + self.refine(x))