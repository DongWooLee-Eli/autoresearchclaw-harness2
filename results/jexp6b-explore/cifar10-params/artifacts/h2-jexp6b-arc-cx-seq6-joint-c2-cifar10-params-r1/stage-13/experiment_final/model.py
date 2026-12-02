"""Compact CIFAR-10 classifier with 1,690 elements after fusion."""

from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, *, groups=1, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) // 2, groups=groups, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(3, 8),
            nn.MaxPool2d(2),
            nn.ZeroPad2d((0, 1, 0, 1)),
            conv_block(8, 12, groups=2, kernel_size=2),
            nn.MaxPool2d(2),
            conv_block(12, 12, groups=12),
            conv_block(12, 20, kernel_size=1),
            nn.MaxPool2d(2),
            conv_block(20, 20, groups=20),
            conv_block(20, 32, groups=2, kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def fold_batch_norm(self):
        """Replace each trained convolution and normalization with one convolution."""
        for block in self.net:
            if isinstance(block, nn.Sequential) and len(block) == 3:
                conv, norm, _ = block
                block[0] = fuse_conv_bn_eval(conv, norm)
                del block[1]

    def forward(self, x):
        return self.net(x)