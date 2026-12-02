"""CIFAR-10 classifier with 1,329 elements after pruning and inference fusion."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def depthwise_conv(channels, dilation=1):
    return nn.Conv2d(
        channels,
        channels,
        kernel_size=3,
        padding=dilation,
        dilation=dilation,
        groups=channels,
        bias=False,
    )

class MixedDilation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local = depthwise_conv(channels // 2)
        self.wide = depthwise_conv(channels // 2, dilation=2)

    def forward(self, x):
        local, wide = x.chunk(2, dim=1)
        return torch.cat((self.local(local), self.wide(wide)), dim=1)

class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, spatial=None):
        super().__init__()
        self.depthwise = depthwise_conv(in_channels) if spatial is None else spatial
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU(inplace=True)
        self.residual = in_channels == out_channels
        self.register_buffer("residual_indices", None)

    def forward(self, x):
        features = self.norm(self.pointwise(self.depthwise(x)))
        if self.residual:
            skip = x
            if self.residual_indices is not None:
                skip = skip.index_select(1, self.residual_indices)
            features = features + skip
        return self.activation(features)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_pad = nn.ZeroPad2d((0, 1, 0, 1))
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 2, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
        )
        self.features = nn.Sequential(
            SeparableBlock(8, 8),
            nn.MaxPool2d(2),
            SeparableBlock(8, 12),
            SeparableBlock(12, 12),
            nn.MaxPool2d(2),
            SeparableBlock(12, 16),
            SeparableBlock(16, 16, spatial=MixedDilation(16)),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.vertical_weight = nn.Parameter(torch.zeros(16))
        self.classifier = nn.Linear(16, 10)
        self.reference_logits = False

    def forward(self, x):
        x = self.features(self.stem(self.stem_pad(x)))
        top, bottom = self.pool(x).squeeze(-1).unbind(dim=2)
        features = 0.5 * (top + bottom) + self.vertical_weight * (top - bottom)
        logits = self.classifier(features)
        if self.reference_logits:
            logits = F.pad(logits, (0, 1))
        return logits

    @torch.no_grad()
    def prune_output_channels(self, count):
        """Keep the final channels with the strongest class-discriminating weights."""
        block = self.features[-1]
        projection = block.pointwise
        norm = block.norm
        classifier = self.classifier

        centered = classifier.weight - classifier.weight.mean(dim=0, keepdim=True)
        importance = centered.square().sum(dim=0)
        kept = importance.topk(count).indices.sort().values
        options = {"device": classifier.weight.device, "dtype": classifier.weight.dtype}

        new_projection = nn.Conv2d(
            projection.in_channels, count, 1, bias=False, **options
        ).to(memory_format=torch.channels_last)
        new_projection.weight.copy_(projection.weight.index_select(0, kept))

        new_norm = nn.BatchNorm2d(
            count, eps=norm.eps, momentum=norm.momentum, **options
        )
        new_norm.weight.copy_(norm.weight.index_select(0, kept))
        new_norm.bias.copy_(norm.bias.index_select(0, kept))
        new_norm.running_mean.copy_(norm.running_mean.index_select(0, kept))
        new_norm.running_var.copy_(norm.running_var.index_select(0, kept))
        new_norm.num_batches_tracked.copy_(norm.num_batches_tracked)

        new_classifier = nn.Linear(count, classifier.out_features, **options)
        new_classifier.weight.copy_(classifier.weight.index_select(1, kept))
        new_classifier.bias.copy_(classifier.bias)

        block.pointwise = new_projection.train(self.training)
        block.norm = new_norm.train(self.training)
        block.residual_indices = kept
        self.vertical_weight = nn.Parameter(self.vertical_weight.index_select(0, kept))
        self.classifier = new_classifier.train(self.training)

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold batch normalization and express class scores relative to the last class."""
        if isinstance(self.stem[1], nn.BatchNorm2d):
            self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
            self.stem[1] = nn.Identity()

        for block in self.features:
            if isinstance(block, SeparableBlock) and isinstance(block.norm, nn.BatchNorm2d):
                block.pointwise = fuse_conv_bn_eval(block.pointwise, block.norm)
                block.norm = nn.Identity()

        if not self.reference_logits:
            classifier = self.classifier
            reference_head = nn.Linear(
                classifier.in_features,
                classifier.out_features - 1,
                device=classifier.weight.device,
                dtype=classifier.weight.dtype,
            )
            reference_head.weight.copy_(classifier.weight[:-1] - classifier.weight[-1])
            reference_head.bias.copy_(classifier.bias[:-1] - classifier.bias[-1])
            self.classifier = reference_head.train(False)
            self.reference_logits = True