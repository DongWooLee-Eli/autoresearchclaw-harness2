"""Compact CIFAR-10 classifier with a shared global readout."""

from torch import nn, no_grad, zeros
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def conv_block(in_channels, out_channels, kernel_size, groups=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, groups=groups, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )

def separable_block(in_channels, out_channels, pointwise_groups=1):
    return nn.Sequential(
        conv_block(in_channels, in_channels, 3, groups=in_channels),
        conv_block(in_channels, out_channels, 1, groups=pointwise_groups),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 8, 3),
            nn.MaxPool2d(2),
            separable_block(8, 12),
            nn.MaxPool2d(2),
            separable_block(12, 24),
        )
        self.refine = separable_block(24, 24, pointwise_groups=4)
        self.region_pool = nn.AdaptiveAvgPool2d(2)
        self.vertical_weight = nn.Parameter(zeros(24))
        self.classifier = nn.Linear(24, 10)

    @no_grad()
    def prepare_for_inference(self):
        self.train(False)
        for block in list(self.modules()):
            if (
                isinstance(block, nn.Sequential)
                and len(block) == 3
                and isinstance(block[0], nn.Conv2d)
                and isinstance(block[1], nn.BatchNorm2d)
            ):
                block[0] = fuse_conv_bn_eval(block[0], block[1])
                del block[1]

        head = self.classifier
        if head.out_features == 10:
            relative_head = nn.Linear(
                head.in_features, 9, device=head.weight.device, dtype=head.weight.dtype
            )
            relative_head.weight.copy_(head.weight[:-1] - head.weight[-1])
            relative_head.bias.copy_(head.bias[:-1] - head.bias[-1])
            self.classifier = relative_head.train(False)

    def forward(self, x):
        x = self.features(x)
        x = self.region_pool(x + self.refine(x))
        pooled = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        vertical = (x[:, :, 0] - x[:, :, 1]).mean(dim=2)
        logits = self.classifier(pooled + self.vertical_weight * vertical)
        if self.classifier.out_features == 9:
            logits = F.pad(logits, (0, 1))
        return logits