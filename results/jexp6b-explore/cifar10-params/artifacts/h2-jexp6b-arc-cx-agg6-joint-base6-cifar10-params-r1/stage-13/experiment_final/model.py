"""Compact convolutional classifier for 32-by-32 RGB images."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

def depthwise_conv(channels):
    return nn.Conv2d(
        channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
    )

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        depthwise_conv(in_channels),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class ReferenceClassHead(nn.Module):
    """Compute logits relative to the last class, whose logit is zero."""

    def __init__(self, classifier):
        super().__init__()
        weight = classifier.weight.detach()
        bias = classifier.bias.detach()
        self.weight = nn.Parameter(weight[:-1] - weight[-1:], requires_grad=False)
        self.bias = nn.Parameter(bias[:-1] - bias[-1:], requires_grad=False)

    def forward(self, features):
        return F.pad(F.linear(features, self.weight, self.bias), (0, 1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        final_channels = 16
        self.spatial_channels = 8

        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.middle = separable_conv(12, 14)
        self.pool = nn.MaxPool2d(2)
        self.final = separable_conv(14, final_channels)
        self.refine = nn.Sequential(
            depthwise_conv(final_channels),
            nn.BatchNorm2d(final_channels),
            nn.SiLU(),
        )
        self.classifier = nn.Linear(final_channels + self.spatial_channels, 10)

    def forward(self, x):
        x = self.final(self.pool(self.middle(self.stem(x))))
        x = x + self.refine(x)
        global_mean = x.mean(dim=(2, 3))
        top, bottom = x[:, :self.spatial_channels].chunk(2, dim=2)
        vertical_difference = top.mean(dim=(2, 3)) - bottom.mean(dim=(2, 3))
        return self.classifier(torch.cat((global_mean, vertical_difference), dim=1))

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold BatchNorm and express the classifier relative to one class."""
        self.train(False)
        for layers, conv_index in (
            (self.stem, 0),
            (self.middle, 1),
            (self.final, 1),
            (self.refine, 0),
        ):
            norm_index = conv_index + 1
            norm = layers[norm_index]
            if isinstance(norm, nn.BatchNorm2d):
                layers[conv_index] = fuse_conv_bn_eval(layers[conv_index], norm)
                layers[norm_index] = nn.Identity()

        if isinstance(self.classifier, nn.Linear):
            self.classifier = ReferenceClassHead(self.classifier).train(False)