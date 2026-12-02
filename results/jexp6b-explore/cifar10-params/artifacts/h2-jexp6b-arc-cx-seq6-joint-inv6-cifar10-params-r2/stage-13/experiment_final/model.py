"""Compact spatial classifier for CIFAR-10."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def spatial_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CompressionBlend(nn.Module):
    def __init__(self, dense, compact):
        super().__init__()
        self.dense = dense.requires_grad_(False)
        self.compact = compact
        self.dense_fraction = 1.0

    def forward(self, x):
        return torch.lerp(self.compact(x), self.dense(x), self.dense_fraction)

class UnitTapVertical(nn.Module):
    """Depthwise vertical filter with one fixed unit coefficient."""

    def __init__(self, weight, pivot):
        super().__init__()
        self.pivot = pivot
        self.other_taps = tuple(i for i in range(3) if i != pivot)
        self.weight = nn.Parameter(weight[:, self.other_taps].contiguous())

    def forward(self, x):
        height = x.size(2)
        padded = F.pad(x, (0, 0, 1, 1))
        result = padded[:, :, self.pivot:self.pivot + height]
        for column, tap in enumerate(self.other_taps):
            result = result + padded[:, :, tap:tap + height] * self.weight[:, column, None, None]
        return result

class SpatialHead(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        weight = classifier.weight.reshape(10, -1, 4).permute(1, 0, 2)
        left, singular, right = torch.linalg.svd(weight, full_matrices=False)
        scale = singular[:, :2].sqrt()
        spatial = right[:, :2] * scale.unsqueeze(-1)
        mixing = left[:, :, :2] * scale.unsqueeze(1)
        extra = singular[:, 1].topk(8).indices
        self.register_buffer("extra", extra)
        self.primary = nn.Parameter(spatial[:, 0].contiguous())
        self.secondary = nn.Parameter(spatial[extra, 1].contiguous())
        self.mixing = nn.Parameter(
            torch.cat((mixing[:, :, 0], mixing[extra, :, 1]), dim=0).T.contiguous()
        )
        self.bias = nn.Parameter(classifier.bias.detach().clone())

    def forward(self, x):
        cells = x.flatten(2)
        first = (cells * self.primary).sum(dim=-1)
        if self.extra is None:
            extra_cells = cells[:, :self.secondary.size(0)]
        else:
            extra_cells = cells.index_select(1, self.extra)
        second = (extra_cells * self.secondary).sum(dim=-1)
        logits = nn.functional.linear(torch.cat((first, second), dim=1), self.mixing, self.bias)
        return nn.functional.pad(logits, (0, 10 - logits.size(1)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            spatial_block(8, 12),
            spatial_block(12, 12),
            nn.MaxPool2d(2),
            spatial_block(12, 16),
            spatial_block(16, 16),
            spatial_block(16, 20),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(20 * 4, 10))

    def forward(self, x):
        return self.head(self.net(x))

    def fuse_for_inference(self):
        self.train(False)
        for block in tuple(self.modules()):
            if isinstance(block, nn.Sequential):
                for index in range(len(block) - 1):
                    conv, norm = block[index], block[index + 1]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        block[index] = fuse_conv_bn_eval(conv, norm)
                        block[index + 1] = nn.Identity()

    @torch.no_grad()
    def start_compression(self):
        for block, rank in zip(self.net[-4:-1], (4, 6, 6)):
            depthwise, pointwise = block[:2]
            channels = depthwise.in_channels
            left, singular, right = torch.linalg.svd(
                depthwise.weight[:, 0], full_matrices=False
            )
            scale = singular[:, :1].sqrt()
            vertical = nn.Conv2d(
                channels, channels, (3, 1), padding=(1, 0), groups=channels, bias=False
            )
            horizontal = nn.Conv2d(
                channels, channels, (1, 3), padding=(0, 1), groups=channels, bias=False
            )
            vertical.weight = nn.Parameter((left[:, :, 0] * scale)[:, None, :, None])
            horizontal.weight = nn.Parameter((right[:, 0] * scale)[:, None, None, :])
            block[0] = CompressionBlend(depthwise, nn.Sequential(vertical, horizontal))

            left, singular, right = torch.linalg.svd(
                pointwise.weight.flatten(1), full_matrices=False
            )
            scale = singular[:rank].sqrt()
            first = nn.Conv2d(pointwise.in_channels, rank, 1, bias=False)
            second = nn.Conv2d(rank, pointwise.out_channels, 1, bias=False)
            first.weight = nn.Parameter(
                (right[:rank] * scale[:, None])[:, :, None, None].contiguous()
            )
            second.weight = nn.Parameter(
                (left[:, :rank] * scale)[:, :, None, None].contiguous()
            )
            block[1] = CompressionBlend(pointwise, nn.Sequential(first, second))
        self.head = CompressionBlend(self.head, SpatialHead(self.head[-1]))

    def set_dense_fraction(self, fraction):
        for block in self.net[-4:-1]:
            block[0].dense_fraction = fraction
            block[1].dense_fraction = fraction
        self.head.dense_fraction = fraction

    def finish_compression(self):
        for block in self.net[-4:-1]:
            block[0] = block[0].compact
            first, second = block[1].compact
            block[1] = first
            block.insert(2, second)
        self.head = self.head.compact

    @torch.no_grad()
    def compact_inference(self):
        for block in self.net[-4:-1]:
            axial = block[0]
            vertical, horizontal = axial
            weight = vertical.weight[:, 0, :, 0]
            relative = weight.abs() / weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            pivot = int(relative.amin(dim=0).argmax().item())
            scale = weight[:, pivot]
            if relative[:, pivot].min().item() >= 0.05:
                axial[0] = UnitTapVertical(weight / scale[:, None], pivot)
                horizontal.weight.mul_(scale[:, None, None, None])

        head = self.head
        # Put the channels with a second spatial component first.
        channels = torch.arange(head.primary.size(0), device=head.primary.device)
        remaining = channels[~torch.isin(channels, head.extra)]
        order = torch.cat((head.extra, remaining))
        output_conv = self.net[-2][2]
        output_conv.weight.copy_(output_conv.weight[order])
        output_conv.bias.copy_(output_conv.bias[order])
        head.primary = nn.Parameter(head.primary[order])
        head.mixing = nn.Parameter(
            head.mixing[:, torch.cat((order, channels[:head.secondary.size(0)] + channels.numel()))]
        )
        head.extra = None

        self.remove_logit_offset()

    @torch.no_grad()
    def remove_logit_offset(self):
        # Store nine differences against class nine. A shared offset cancels in argmax.
        head = self.head
        head.mixing = nn.Parameter(head.mixing[:-1] - head.mixing[-1:])
        head.bias = nn.Parameter(head.bias[:-1] - head.bias[-1:])