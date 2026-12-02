"""Compact CIFAR-10 classifier with a direct spatial readout."""
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 24, 1, groups=2, bias=False),
            nn.ChannelShuffle(2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 24, 3, padding=1, groups=24, bias=False),
            nn.Conv2d(24, 16, 1, groups=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(16 * 2, 10),
        )

    def forward(self, x):
        return self.net(x.mul(2).sub(1))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.train(False)
        (
            stem, stem_bn, stem_relu, stem_pool,
            depthwise1, pointwise1, shuffle, middle_bn, middle_relu, middle_pool,
            depthwise2, pointwise2, final_bn, final_relu,
            spatial_pool, flatten, classifier,
        ) = self.net

        # Move normalization before the shuffle by undoing the channel permutation.
        groups = shuffle.groups
        channels = torch.arange(pointwise1.out_channels, device=pointwise1.weight.device)
        inverse = channels.reshape(groups, -1).transpose(0, 1).reshape(-1).argsort()
        for tensor in (middle_bn.weight, middle_bn.bias, middle_bn.running_mean, middle_bn.running_var):
            tensor.copy_(tensor[inverse])

        self.net = nn.Sequential(
            fuse_conv_bn_eval(stem, stem_bn), stem_relu, stem_pool,
            depthwise1, fuse_conv_bn_eval(pointwise1, middle_bn), shuffle,
            middle_relu, middle_pool,
            depthwise2, fuse_conv_bn_eval(pointwise2, final_bn), final_relu,
            spatial_pool, flatten, classifier,
        )
        self.train(False)