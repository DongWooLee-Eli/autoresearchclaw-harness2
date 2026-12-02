import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvActivation(nn.Sequential):
    def __init__(self, in_channels, out_channels, groups=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def fold_batch_norm(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        del self[1]

class UnitCenterDepthwise(nn.Module):
    def __init__(self, neighbors):
        super().__init__()
        self.register_buffer("neighbors", neighbors)

    def forward(self, images):
        weights = F.pad(self.neighbors[:, :4], (0, 1), value=1.0)
        weights = torch.cat((weights, self.neighbors[:, 4:]), dim=1)
        kernel = weights.reshape(-1, 1, 3, 3)
        return F.conv2d(images, kernel, padding=1, groups=kernel.shape[0])

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, pointwise_groups):
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            ConvActivation(in_channels, out_channels, groups=pointwise_groups),
        )

    @torch.no_grad()
    def prepare_for_inference(self):
        self[1].fold_batch_norm()

        kernels = self[0].weight.flatten(1)
        centers = kernels[:, 4:5]
        minimum = kernels.abs().amax(dim=1, keepdim=True) * 1e-4
        if not (centers.abs() > minimum).all().item():
            return

        neighbors = torch.cat((kernels[:, :4], kernels[:, 5:]), dim=1) / centers
        projection = self[1][0]
        grouped_weights = projection.weight.reshape(
            projection.groups,
            projection.out_channels // projection.groups,
            projection.in_channels // projection.groups,
            1,
            1,
        )
        grouped_weights.mul_(centers.reshape(projection.groups, 1, -1, 1, 1))
        self[0] = UnitCenterDepthwise(neighbors).eval()

class ReferenceLogits(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.relative = nn.Linear(
            classifier.in_features,
            classifier.out_features - 1,
            device=classifier.weight.device,
            dtype=classifier.weight.dtype,
        )
        with torch.no_grad():
            self.relative.weight.copy_(classifier.weight[:-1] - classifier.weight[-1:])
            self.relative.bias.copy_(classifier.bias[:-1] - classifier.bias[-1:])

    def forward(self, features):
        logits = self.relative(features)
        return torch.cat((logits, torch.zeros_like(logits[:, :1])), dim=1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            ConvActivation(8, 24),
            nn.MaxPool2d(2),
            SeparableConv(24, 32, pointwise_groups=4),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(4),
            SeparableConv(32, 32, pointwise_groups=4),
            nn.MaxPool2d(2),
            nn.ChannelShuffle(4),
            SeparableConv(32, 32, pointwise_groups=4),
        )
        self.classifier = nn.Linear(32, 10)

    def prepare_for_inference(self):
        self.eval()
        for layer in self.features:
            if isinstance(layer, ConvActivation):
                layer.fold_batch_norm()
            elif isinstance(layer, SeparableConv):
                layer.prepare_for_inference()
        self.classifier = ReferenceLogits(self.classifier).eval()

    def forward(self, images):
        features = self.features(images * 4.0 - 2.0)
        return self.classifier(features.mean(dim=(2, 3)))

class FlipAverage(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return 0.5 * (self.model(images) + self.model(images.flip(dims=(-1,))))