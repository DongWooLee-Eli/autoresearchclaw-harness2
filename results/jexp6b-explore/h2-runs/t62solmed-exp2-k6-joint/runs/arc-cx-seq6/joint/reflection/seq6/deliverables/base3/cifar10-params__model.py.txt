"""CIFAR-10 CNN with 1,693 parameter and buffer elements after fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=False,
        ),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            separable_conv(12, 16),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            separable_conv(16, 24),
            nn.SiLU(inplace=True),
        )
        # Dense projections mix channels before the depthwise residual block.
        self.refine = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=3, padding=1, groups=24, bias=False),
            nn.BatchNorm2d(24),
        )
        self.activation = nn.SiLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.vertical_scale = nn.Parameter(torch.zeros(24))
        self.classifier = nn.Linear(24, 10)

    def forward(self, x):
        features = self.features((x - 0.5) * 4.0)
        features = self.activation(features + self.refine(features))
        top, bottom = self.pool(features).flatten(2).unbind(dim=2)
        mean = (top + bottom) * 0.5
        contrast = (top - bottom) * 0.5
        logits = self.classifier(mean + self.vertical_scale * contrast)
        if self.classifier.out_features == 9:
            logits = F.pad(logits, (0, 1))
        return logits

    @torch.no_grad()
    def fuse_for_inference(self):
        self.train(False)
        for block in tuple(self.modules()):
            if isinstance(block, nn.Sequential):
                for index in range(len(block) - 1):
                    conv, norm = block[index], block[index + 1]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        block[index] = fuse_conv_bn_eval(conv, norm)
                        block[index + 1] = nn.Identity()

        head = self.classifier
        if head.out_features == 10:
            relative_head = nn.Linear(
                head.in_features,
                9,
                device=head.weight.device,
                dtype=head.weight.dtype,
            )
            relative_head.weight.copy_(head.weight[:-1] - head.weight[-1:])
            relative_head.bias.copy_(head.bias[:-1] - head.bias[-1:])
            self.classifier = relative_head.train(False)