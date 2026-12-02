"""Compact CIFAR-10 classifier."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_conv(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1,
            groups=in_channels, bias=False,
        ),
        nn.Conv2d(
            in_channels, out_channels, 1, groups=pointwise_groups, bias=False,
        ),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            separable_conv(8, 12),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.shared_conv = separable_conv(12, 12, pointwise_groups=2)
        self.feature_norm = nn.BatchNorm2d(12)
        self.residual_norm = nn.BatchNorm2d(12)
        self.refine_norm = nn.BatchNorm2d(12)
        self.pool = nn.MaxPool2d(2)
        self.activation = nn.SiLU()
        self.classifier = nn.Sequential(
            separable_conv(12, 16, pointwise_groups=4),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(16 * 2, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.feature_norm(self.shared_conv(x))
        x = self.pool(self.activation(F.channel_shuffle(x, 2)))
        update = F.channel_shuffle(self.residual_norm(self.shared_conv(x)), 2)
        x = self.activation(x + update)
        update = F.channel_shuffle(self.refine_norm(self.shared_conv(x)), 2)
        x = self.activation(x + 0.5 * update)
        return self.classifier(x)

    @torch.no_grad()
    def select_classifier_channels(self):
        norm = self.classifier[1]
        weight = self.classifier[-1].weight.reshape(10, 16, 2)
        centered = weight - weight.mean(dim=0, keepdim=True)
        importance = centered.square().sum(dim=(0, 2)) * norm.weight.square()
        drop = importance.reshape(4, 4).argmin(dim=1, keepdim=True)
        keep = torch.arange(4, device=weight.device).expand(4, -1) != drop
        return keep.flatten()

    @torch.no_grad()
    def compact_classifier(self, keep):
        # The final normalization has already been fused into this convolution.
        pointwise = self.classifier[0][1]
        head = self.classifier[-1]
        conv = nn.Conv2d(
            12, 12, 1, groups=4, device=pointwise.weight.device,
            dtype=pointwise.weight.dtype,
        )
        conv.weight.copy_(pointwise.weight[keep])
        conv.bias.copy_(pointwise.bias[keep])
        linear = nn.Linear(24, 10, device=head.weight.device, dtype=head.weight.dtype)
        linear.weight.copy_(head.weight.reshape(10, 16, 2)[:, keep].reshape(10, 24))
        linear.bias.copy_(head.bias)
        self.classifier[0][1] = conv
        self.classifier[-1] = linear

    @torch.no_grad()
    def prepare_for_inference(self, keep):
        self.eval()

        # Fold normalization into each convolution with its own weights.
        self.features[0] = fuse_conv_bn_eval(self.features[0], self.features[1])
        self.features[1] = nn.Identity()
        self.features[3][1] = fuse_conv_bn_eval(
            self.features[3][1], self.features[4]
        )
        self.features[4] = nn.Identity()
        self.classifier[0][1] = fuse_conv_bn_eval(
            self.classifier[0][1], self.classifier[1]
        )
        self.classifier[1] = nn.Identity()
        self.compact_classifier(keep)

        for block in (self.features[3], self.shared_conv, self.classifier[0]):
            normalize_depthwise(block)

        # Absorb the first affine scale into the shared output filters.
        norms = (self.feature_norm, self.residual_norm, self.refine_norm)
        scales = [norm.weight * (norm.running_var + norm.eps).rsqrt() for norm in norms]
        output_scale = scales[0]
        fold_scale = bool((output_scale.abs() >= 1e-5).all())
        if fold_scale:
            self.shared_conv[1].weight.mul_(output_scale[:, None, None, None])

        for index, (name, norm, scale) in enumerate(zip(
            ("feature_norm", "residual_norm", "refine_norm"), norms, scales
        )):
            bias = norm.bias - norm.running_mean * scale
            if fold_scale and index == 0:
                setattr(self, name, ChannelAffine(bias))
            else:
                relative_scale = scale / output_scale if fold_scale else scale
                setattr(self, name, ChannelAffine(bias, relative_scale))

        self.classifier[-1] = RelativeLogits(self.classifier[-1])
        self.eval()

class RelativeLogits(nn.Linear):
    def __init__(self, linear):
        super().__init__(
            linear.in_features, linear.out_features - 1,
            bias=linear.bias is not None,
            device=linear.weight.device, dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            self.weight.copy_(linear.weight[1:] - linear.weight[:1])
            if linear.bias is not None:
                self.bias.copy_(linear.bias[1:] - linear.bias[:1])

    def forward(self, x):
        return F.pad(super().forward(x), (1, 0))

class ChannelAffine(nn.Module):
    def __init__(self, bias, scale=None):
        super().__init__()
        self.bias = nn.Parameter(bias.reshape(1, -1, 1, 1))
        self.scale = None if scale is None else nn.Parameter(scale.reshape(1, -1, 1, 1))

    def forward(self, x):
        if self.scale is not None:
            x = x * self.scale
        return x + self.bias

class UnitCenterDepthwise(nn.Module):
    def __init__(self, coefficients):
        super().__init__()
        self.coefficients = nn.Parameter(coefficients)

    def forward(self, x):
        before, after = self.coefficients.split(4, dim=1)
        kernel = torch.cat((F.pad(before, (0, 1), value=1.0), after), dim=1)
        return F.conv2d(x, kernel.reshape(-1, 1, 3, 3), padding=1, groups=x.size(1))

@torch.no_grad()
def normalize_depthwise(block):
    depthwise, pointwise = block
    flat = depthwise.weight.flatten(1)
    center = flat[:, 4]
    if not bool((center.abs() >= 1e-5).all()):
        return

    coefficients = torch.cat((flat[:, :4], flat[:, 5:]), dim=1) / center[:, None]
    block[0] = UnitCenterDepthwise(coefficients)
    group_shape = (pointwise.groups, -1, pointwise.in_channels // pointwise.groups, 1, 1)
    grouped_weight = pointwise.weight.view(group_shape)
    grouped_weight.mul_(center.reshape(pointwise.groups, 1, -1, 1, 1))