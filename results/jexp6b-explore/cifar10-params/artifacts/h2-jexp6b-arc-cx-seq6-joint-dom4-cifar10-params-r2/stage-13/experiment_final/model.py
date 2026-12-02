"""Compact CIFAR-10 model with a factorized color stem."""
from torch import cat, nn, no_grad
from torch.nn.utils.fusion import fuse_conv_bn_eval

def depthwise_conv(channels, kernel_size, padding):
    return nn.Conv2d(
        channels, channels, kernel_size, padding=padding, groups=channels, bias=False
    )

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, *, groups=1, separable=False, axial=False, pointwise=False, rank=None):
        super().__init__()
        self.spatial = nn.Identity()
        kernel_size, padding = (1, 0) if pointwise else (3, 1)
        if axial:
            self.spatial = depthwise_conv(in_channels, (1, 3), (0, 1))
            kernel_size, padding = (3, 1), (1, 0)
        if separable:
            vertical_or_square = depthwise_conv(in_channels, kernel_size, padding)
            self.spatial = nn.Sequential(self.spatial, vertical_or_square)
            kernel_size, padding = 1, 0

        if rank is not None:
            self.spatial = nn.Sequential(
                self.spatial, nn.Conv2d(in_channels, rank, 1, bias=False)
            )
            in_channels = rank

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=padding,
            groups=groups, bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.norm(self.conv(self.spatial(x))))

    def fuse_for_inference(self):
        self.conv = fuse_conv_bn_eval(self.conv, self.norm)
        self.norm = nn.Identity()

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 3, 1, bias=False),
            ConvBlock(3, 12, groups=3),
            nn.MaxPool2d(2),
            ConvBlock(12, 12, pointwise=True),
            ConvBlock(12, 16, separable=True),
            nn.MaxPool2d(2),
        )
        self.expand = ConvBlock(16, 20, separable=True, axial=True, rank=6)
        self.refine = ConvBlock(20, 20, groups=20)
        self.pool = nn.AvgPool2d((4, 8))
        self.classifier = nn.Linear(24, 10)
        self.reference_logit = False

    def forward(self, x):
        early = self.features(x)
        shared, extra = self.expand(early).split((16, 4), dim=1)
        features = cat((shared + 0.5 * early, extra), dim=1)
        pooled = self.pool(features + self.refine(features))
        global_features, regional_features = pooled.split((16, 4), dim=1)
        descriptor = cat(
            (global_features.mean(dim=(2, 3)), regional_features.flatten(1)), dim=1
        )
        logits = self.classifier(descriptor)
        if self.reference_logit:
            logits = cat((logits, logits.new_zeros((logits.size(0), 1))), dim=1)
        return logits

    @no_grad()
    def fuse_for_inference(self):
        self.eval()
        for block in self.features:
            if isinstance(block, ConvBlock):
                block.fuse_for_inference()
        self.expand.fuse_for_inference()
        self.refine.fuse_for_inference()

        # Subtract the last class logit so it can be represented by zero.
        weight, bias = self.classifier.weight, self.classifier.bias
        relative = nn.Linear(weight.size(1), 9, device=weight.device, dtype=weight.dtype)
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1])
        self.classifier = relative.eval()
        self.reference_logit = True