"""Compact CIFAR-10 classifier."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, pointwise_groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(
                in_channels, out_channels, 1, groups=pointwise_groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

class ReferenceLogitHead(nn.Linear):
    """Predict logits relative to a final class with a fixed zero logit."""

    def forward(self, x):
        return F.pad(super().forward(x), (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            SeparableConv(12, 12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.project = SeparableConv(12, 20)
        self.refine = SeparableConv(20, 20, pointwise_groups=10)
        self.activate = nn.SiLU()
        self.pool = nn.AvgPool2d(4)
        self.spatial_weights = nn.Parameter(torch.full((20, 4), 0.25))
        self.head = nn.Linear(12 + 20, 10)

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold batch norms and remove redundant classifier coefficients."""
        self.eval()
        for block in self.modules():
            if not isinstance(block, nn.Sequential):
                continue
            for index, layer in enumerate(block):
                if isinstance(layer, nn.BatchNorm2d):
                    block[index - 1] = fuse_conv_bn_eval(block[index - 1], layer)
                    block[index] = nn.Identity()
        if isinstance(self.head, ReferenceLogitHead):
            return
        head = self.head
        relative_head = ReferenceLogitHead(
            head.in_features, head.out_features - 1,
            device=head.weight.device, dtype=head.weight.dtype,
        )
        relative_weight = head.weight[:-1] - head.weight[-1:]

        # Give each spatial row unit L1 norm and a nonnegative last entry.
        # Move its signed scale into the corresponding classifier column.
        weights = self.spatial_weights
        magnitude = weights.abs().sum(dim=1, keepdim=True)
        scale = torch.where(weights[:, -1:] < 0, -magnitude, magnitude)
        divisor = torch.where(magnitude > 0, scale, 1.0)
        self.spatial_weights = nn.Parameter(weights[:, :-1] / divisor)
        relative_weight[:, -weights.size(0):].mul_(scale.flatten())
        relative_head.weight.copy_(relative_weight)
        relative_head.bias.copy_(head.bias[:-1] - head.bias[-1:])
        self.head = relative_head.eval()

    def forward(self, x):
        early = self.stem(x * 4.0 - 2.0)
        features = self.activate(self.project(early))
        features = self.activate(features + self.refine(features))
        quadrants = self.pool(features).flatten(2)
        weights = self.spatial_weights
        if isinstance(self.head, ReferenceLogitHead):
            last_weight = (1.0 - weights.abs().sum(dim=1, keepdim=True)).clamp_min(0)
            weights = torch.cat((weights, last_weight), dim=1)
        spatial = (quadrants * weights).sum(dim=2)
        pooled = torch.cat((early.mean(dim=(2, 3)), spatial), dim=1)
        return self.head(pooled)