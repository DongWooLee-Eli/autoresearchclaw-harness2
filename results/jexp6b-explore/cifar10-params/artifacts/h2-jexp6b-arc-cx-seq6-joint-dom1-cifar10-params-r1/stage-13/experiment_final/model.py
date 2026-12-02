import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvStage(nn.Module):
    def __init__(self, spatial, out_channels, *, groups=1):
        super().__init__()
        self.spatial = spatial
        self.conv = nn.Conv2d(
            spatial.out_channels,
            out_channels,
            kernel_size=1,
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.norm(self.conv(self.spatial(x)))
        return F.max_pool2d(F.relu(x, inplace=True), 2)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        final_channels = 40
        self.stem = ConvStage(
            nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False), 16
        )
        self.middle = ConvStage(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=16, bias=False),
            32,
            groups=4,
        )
        self.shuffle = nn.ChannelShuffle(4)
        self.final = ConvStage(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False),
            final_channels,
            groups=4,
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(final_channels * 2, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.shuffle(self.middle(x))
        x = self.pool(self.final(x))
        logits = self.classifier(x.flatten(1))
        if self.classifier.out_features == 9:
            logits = F.pad(logits, (0, 1))
        return logits

    @torch.no_grad()
    def convert_for_inference(self):
        self.train(False)
        if self.classifier.out_features == 9:
            return

        for stage in (self.stem, self.middle, self.final):
            stage.conv = fuse_conv_bn_eval(stage.conv, stage.norm)
            stage.norm = nn.Identity()

        classifier = self.classifier
        weight, bias = classifier.weight, classifier.bias
        relative = nn.Linear(
            classifier.in_features, 9, device=weight.device, dtype=weight.dtype
        )
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = relative
        self.train(False)