import torch.nn as nn
from torch.nn.utils import fuse_conv_bn_eval

def spatial_mix(in_channels, out_channels, groups, pointwise_groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=groups, bias=False),
        nn.BatchNorm2d(in_channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(in_channels, out_channels, 1, groups=pointwise_groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 4, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(4),
            nn.SiLU(inplace=True),
            nn.Conv2d(4, 8, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.stage = nn.Sequential(
            spatial_mix(8, 12, groups=4),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            spatial_mix(12, 12, groups=12),
            nn.SiLU(inplace=True),
        )
        self.refine = spatial_mix(12, 12, groups=12, pointwise_groups=2)
        self.head = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(12 * 2, 5, bias=False),
            nn.Linear(5, 10),
        )

    def forward(self, x):
        x = self.stage(self.stem(x))
        return self.head(x + self.refine(x))

    def fuse_for_inference(self):
        self.eval()
        for block in (self.stem, self.stage[0], self.stage[3], self.refine):
            for index, layer in enumerate(block):
                if isinstance(layer, nn.BatchNorm2d):
                    block[index - 1] = fuse_conv_bn_eval(block[index - 1], layer)
                    block[index] = nn.Identity()