import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.expand = nn.Conv2d(channels // 8, channels, kernel_size=1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3), keepdim=True)
        return x * (2 * self.expand(F.silu(self.reduce(pooled))).sigmoid())

class ResidualBlock(nn.Module):
    def __init__(self, channels, gated=False):
        super().__init__()
        self.branch = nn.Sequential(
            conv_bn(channels, channels),
            nn.GELU(),
            conv_bn(channels, channels),
        )
        self.gate = ChannelGate(channels) if gated else nn.Identity()
        nn.init.constant_(self.branch[-1][-1].weight, 0.2)

    def forward(self, x):
        return F.gelu(x + self.gate(self.branch(x)))

def stage(in_channels, out_channels, blocks, gated=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        *(
            ResidualBlock(out_channels, gated=gated and index == blocks - 1)
            for index in range(blocks)
        ),
    )

class CNN(nn.Module):
    def __init__(self, whitening_weights):
        super().__init__()
        self.register_buffer("whitening_weights", whitening_weights)
        self.whitening_bias = nn.Parameter(torch.zeros(24))
        self.learned_stem = conv_bn(3, 24)

        self.stage1 = stage(48, 96, 1)
        self.stage2 = stage(96, 192, 2, gated=True)
        self.stage3 = stage(192, 384, 3, gated=True)
        self.context = conv_bn(192, 96, kernel_size=1)
        self.attention = nn.Conv2d(384, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.attention.weight)

        features = 384 * 6 + 96
        self.head = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.15),
            nn.Linear(features, 100),
        )
        self.auxiliary = nn.Sequential(
            nn.LayerNorm(192 * 5),
            nn.Dropout(0.15),
            nn.Linear(192 * 5, 100),
        )

    def forward(self, x):
        padded = F.pad(x, (0, 1, 0, 1), mode="reflect")
        edges = F.conv2d(padded, self.whitening_weights, self.whitening_bias)
        x = self.stage1(F.gelu(torch.cat((edges, self.learned_stem(x)), dim=1)))
        middle = self.stage2(x)
        x = self.stage3(middle)

        spatial = F.adaptive_avg_pool2d(x, 2).flatten(1)
        strongest = x.amax(dim=(2, 3))
        weights = self.attention(x).flatten(2).float().softmax(dim=-1)
        attended = (x.flatten(2).float() * weights).sum(dim=-1).to(x.dtype)
        context = F.gelu(self.context(middle)).mean(dim=(2, 3))
        logits = self.head(torch.cat((spatial, strongest, attended, context), dim=1))

        auxiliary = None
        if self.training:
            layout = F.adaptive_avg_pool2d(middle, 2).flatten(1)
            peaks = middle.amax(dim=(2, 3))
            auxiliary = self.auxiliary(torch.cat((layout, peaks), dim=1))
        return logits, auxiliary