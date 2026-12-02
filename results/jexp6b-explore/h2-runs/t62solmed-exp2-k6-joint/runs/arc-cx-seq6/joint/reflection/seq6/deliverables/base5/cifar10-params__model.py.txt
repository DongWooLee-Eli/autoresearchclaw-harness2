"""Narrow residual CNN with structured pruning of the final feature map."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(
                in_channels, in_channels, kernel_size=3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

class ReferenceLogits(nn.Module):
    """Represent each class logit relative to the final class."""

    def __init__(self, weight, bias):
        super().__init__()
        self.weight = nn.Parameter(weight[:-1] - weight[-1:], requires_grad=False)
        self.bias = nn.Parameter(bias[:-1] - bias[-1:], requires_grad=False)

    def forward(self, features):
        return F.pad(F.linear(features, self.weight, self.bias), (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        final_channels = 10
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.expand = SeparableConv(8, 12)
        self.refine = SeparableConv(12, 12)
        self.activation = nn.SiLU()
        self.head = nn.Sequential(
            nn.MaxPool2d(2),
            SeparableConv(12, final_channels),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 1)),
        )
        self.classifier = nn.Linear(2 * final_channels, 10)
        self.register_buffer("channel_mask", None, persistent=False)

    @torch.no_grad()
    def mask_weakest_final_channel(self):
        norm = self.head[1][2]
        weight = self.classifier.weight.reshape(self.classifier.out_features, -1, 2)
        # Common shifts across classes do not affect the decision.
        centered = weight - weight.mean(dim=0, keepdim=True)
        importance = centered.square().sum(dim=(0, 2)) * norm.weight.square()
        channel_ids = torch.arange(importance.numel(), device=importance.device)
        self.channel_mask = channel_ids != importance.argmin()

    @torch.no_grad()
    def prepare_for_inference(self):
        self.eval()
        if isinstance(self.classifier, ReferenceLogits):
            return

        for block in self.modules():
            if isinstance(block, nn.Sequential):
                for index in range(len(block) - 1):
                    conv, norm = block[index], block[index + 1]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        block[index] = fuse_conv_bn_eval(conv, norm)
                        block[index + 1] = nn.Identity()

        weight = self.classifier.weight
        if self.channel_mask is not None:
            keep = self.channel_mask.nonzero(as_tuple=True)[0]
            conv = self.head[1][1]
            conv.weight = nn.Parameter(conv.weight.index_select(0, keep))
            conv.bias = nn.Parameter(conv.bias.index_select(0, keep))
            conv.out_channels = keep.numel()

            weight = weight.reshape(self.classifier.out_features, -1, 2)
            weight = weight.index_select(1, keep).flatten(1)
            self.channel_mask = None

        self.classifier = ReferenceLogits(weight, self.classifier.bias).eval()

    def forward(self, images):
        features = self.activation(self.expand(self.stem(images)))
        features = self.activation(features + self.refine(features))
        pooled = self.head(features)
        if self.channel_mask is not None:
            pooled = pooled * self.channel_mask.view(1, -1, 1, 1)
        return self.classifier(pooled.flatten(1))