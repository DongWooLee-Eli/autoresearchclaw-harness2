"""Compact depthwise-separable classifier for CIFAR-10."""
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1,
                  groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, 3, padding=1, bias=False),
            nn.BatchNorm2d(6),
            nn.SiLU(),
            nn.Conv2d(6, 12, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            separable_block(12, 12),
            separable_block(12, 16),
            separable_block(16, 20),
        ])
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(20, 10),
        )

    def forward(self, x):
        x = self.pool(self.stem(x))
        x = self.pool(self.blocks[0](x))
        x = self.pool(self.blocks[1](x))
        return self.classifier(self.blocks[2](x))

    def fuse_for_inference(self):
        self.eval()
        self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        self.stem[3] = fuse_conv_bn_eval(self.stem[3], self.stem[4])
        self.stem[4] = nn.Identity()
        for block in self.blocks:
            block[1] = fuse_conv_bn_eval(block[1], block[2])
            block[2] = nn.Identity()