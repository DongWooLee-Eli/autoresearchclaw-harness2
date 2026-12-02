"""Small CIFAR-10 classifier with depthwise separable convolutions."""

from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            separable_conv(12, 12),
            nn.MaxPool2d(2),
            separable_conv(12, 16),
            nn.MaxPool2d(2),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False),
            nn.BatchNorm2d(8),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.global_head = nn.Linear(16, 10)
        self.position_head = nn.Sequential(
            nn.Linear(16, 3, bias=False),
            nn.Linear(3, 10, bias=False),
        )

    def fuse_for_inference(self):
        self.eval()
        # Each pair is adjacent within its sequential block.
        for block, conv_index in (
            (self.features, 0),
            (self.features[3], 1),
            (self.features[5], 1),
            (self.spatial, 0),
        ):
            bn_index = conv_index + 1
            block[conv_index] = fuse_conv_bn_eval(block[conv_index], block[bn_index])
            block[bn_index] = nn.Identity()

    def forward(self, x):
        x = self.features(x)
        # Apply the same eight filters to both halves of the channel axis.
        batch, channels, height, width = x.shape
        x = x.reshape(batch * 2, channels // 2, height, width)
        x = F.relu(x + self.spatial(x))
        x = F.relu(x + 0.5 * self.spatial(x))
        x = self.pool(x.reshape(batch, channels, height, width)).squeeze(-1)
        top, bottom = x.unbind(dim=-1)
        return self.global_head(0.5 * (top + bottom)) + self.position_head(top - bottom)