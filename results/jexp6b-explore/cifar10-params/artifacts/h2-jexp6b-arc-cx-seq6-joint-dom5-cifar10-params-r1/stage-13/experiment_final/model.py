"""CIFAR-10 classifier with shared spatial filters and grouped channel mixing."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SpatialBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups, repeats, own_basis=True):
        super().__init__()
        self.basis = nn.Conv2d(1, 2, 3, padding=1, bias=False) if own_basis else None
        self.coefficients = nn.Parameter(torch.empty(in_channels, 2))
        nn.init.uniform_(self.coefficients, -0.7071, 0.7071)
        self.spatial_bn = nn.BatchNorm2d(in_channels)
        self.identity_bn = nn.BatchNorm2d(in_channels)
        self.register_parameter("identity_scale", None)
        self.register_parameter("spatial_bias", None)
        self.groups = groups
        self.repeats = repeats
        self.pointwise = nn.Conv2d(
            in_channels // repeats, out_channels // repeats, 1,
            groups=groups // repeats, bias=False,
        )
        self.register_parameter("channel_scale", None)
        self.register_parameter("channel_bias", None)
        self.channel_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, basis=None):
        n, c, h, w = x.shape
        basis = self.basis if basis is None else basis
        responses = basis(x.reshape(n * c, 1, h, w)).reshape(n, c, 2, h, w)
        spatial = (responses * self.coefficients[None, :, :, None, None]).sum(dim=2)
        if self.identity_bn is not None:
            spatial = self.spatial_bn(spatial) + self.identity_bn(x)
        else:
            spatial = spatial + x * self.identity_scale[None, :, None, None]
            spatial = spatial + self.spatial_bias[None, :, None, None]
        spatial = F.silu(spatial)
        mixed = self.pointwise(spatial.reshape(n * self.repeats, c // self.repeats, h, w))
        mixed = mixed.reshape(n, -1, h, w)
        if self.channel_scale is not None:
            mixed = mixed * self.channel_scale[None, :, None, None]
            mixed = mixed + self.channel_bias[None, :, None, None]
        return F.silu(self.channel_bn(mixed))

    @torch.no_grad()
    def fuse(self):
        spatial_bn, identity_bn = self.spatial_bn, self.identity_bn
        spatial_scale = spatial_bn.weight * torch.rsqrt(spatial_bn.running_var + spatial_bn.eps)
        identity_scale = identity_bn.weight * torch.rsqrt(identity_bn.running_var + identity_bn.eps)
        self.coefficients.mul_(spatial_scale[:, None])
        self.identity_scale = nn.Parameter(identity_scale)
        self.spatial_bias = nn.Parameter(
            spatial_bn.bias - spatial_scale * spatial_bn.running_mean
            + identity_bn.bias - identity_scale * identity_bn.running_mean
        )
        bn = self.channel_bn
        scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        self.channel_scale = nn.Parameter(scale)
        self.channel_bias = nn.Parameter(bn.bias - scale * bn.running_mean)
        self.spatial_bn = None
        self.identity_bn = None
        self.channel_bn = nn.Identity()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_basis = nn.Conv2d(1, 4, 3, padding=1, bias=False)
        self.stem = nn.Conv2d(12, 16, 1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.blocks = nn.ModuleList(
            [
                SpatialBlock(16, 24, 2, repeats=2),
                SpatialBlock(24, 32, 4, repeats=2),
                SpatialBlock(32, 32, 8, repeats=8, own_basis=False),
            ]
        )
        self.classifier = nn.Conv2d(32, 10, 1, bias=False)
        self.spatial_weights = nn.Parameter(torch.full((10, 2, 2), 0.25))
        self.class_bias = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        n, c, h, w = x.shape
        x = self.stem_basis(x.reshape(n * c, 1, h, w)).reshape(n, 12, h, w)
        x = F.max_pool2d(F.silu(self.stem_bn(self.stem(x))), 2)
        for block in self.blocks[:-1]:
            x = F.max_pool2d(block(x), 2)
            x = F.channel_shuffle(x, block.groups)
        # Interleave features from the preceding groups before the shared mixer.
        mixed = self.blocks[-1](F.channel_shuffle(x, 8), self.blocks[-2].basis)
        x = F.channel_shuffle(mixed, 4) + 0.5 * x
        class_maps = self.classifier(F.avg_pool2d(x, 2))
        return (class_maps * self.spatial_weights).sum(dim=(2, 3)) + self.class_bias

    def fuse_for_inference(self):
        self.eval()
        self.stem = fuse_conv_bn_eval(self.stem, self.stem_bn)
        self.stem_bn = nn.Identity()
        for block in self.blocks:
            block.fuse()
        return self