"""Compact spatial classifier with foldable batch normalization."""

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(
                in_channels, in_channels, 3, padding=1,
                groups=in_channels, bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def fold_batch_norm(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        self[1] = nn.Identity()
        self[-2] = fuse_conv_bn_eval(self[-2], self[-1])
        self[-1] = nn.Identity()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 10, 3, padding=1, bias=False),
            nn.BatchNorm2d(10),
            nn.SiLU(),
            SeparableConv(10, 10),
            nn.SiLU(),
            nn.MaxPool2d(2),
            SeparableConv(10, 10),
            nn.SiLU(),
            nn.MaxPool2d(2),
            SeparableConv(10, 12),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.refine = SeparableConv(12, 12)
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(12 * 2, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x + self.refine(x))

    def prepare_for_inference(self):
        self.train(False)
        self.features[0] = fuse_conv_bn_eval(self.features[0], self.features[1])
        self.features[1] = nn.Identity()
        for layer in self.features:
            if isinstance(layer, SeparableConv):
                layer.fold_batch_norm()
        self.refine.fold_batch_norm()