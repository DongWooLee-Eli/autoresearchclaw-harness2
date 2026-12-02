"""Patch-whitened CNN with intermediate spatial features."""
import torch.nn as nn
import torch.nn.functional as F

BN_MOMENTUM = 0.4

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=BN_MOMENTUM),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whitening = nn.Conv2d(3, 24, 2, bias=False)
        self.whitening.weight.requires_grad_(False)
        self.stage1 = conv_block(24, 64)
        self.stage2 = conv_block(64, 128)
        self.stage3 = conv_block(128, 192)
        self.classifier = nn.Linear(192, 10)
        self.spatial_classifier = nn.Linear(128 * 4, 10, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        nn.init.zeros_(self.spatial_classifier.weight)

    def forward(self, images):
        features = self.stage1(F.gelu(self.whitening(images)))
        intermediate = self.stage2(features)
        spatial = F.adaptive_avg_pool2d(intermediate, (2, 2)).flatten(1)
        strongest = self.stage3(intermediate).amax(dim=(2, 3))
        return self.classifier(strongest) + 0.5 * self.spatial_classifier(spatial)