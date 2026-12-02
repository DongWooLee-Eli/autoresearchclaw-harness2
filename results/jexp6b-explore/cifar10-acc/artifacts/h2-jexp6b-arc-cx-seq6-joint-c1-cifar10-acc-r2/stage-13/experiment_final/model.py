"""Post-activation residual classifier with an adaptive whitening stem."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // 8)
        self.expand = nn.Linear(channels // 8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        scale = self.expand(F.gelu(self.reduce(x.mean(dim=(2, 3)))))
        return x * (2 * scale.sigmoid())[:, :, None, None]

class ResidualBlock(nn.Module):
    def __init__(self, channels, drop_probability, attention=False):
        super().__init__()
        self.drop_probability = drop_probability
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.layers[-1].weight, 0.1)
        self.attention = ChannelAttention(channels) if attention else nn.Identity()

    def forward(self, x):
        residual = self.attention(self.layers(x))
        if self.training and self.drop_probability > 0:
            keep = torch.rand(x.size(0), 1, 1, 1, device=x.device) >= self.drop_probability
            residual = residual * keep / (1 - self.drop_probability)
        return F.gelu(x + residual)

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels, drop_probabilities, attention=False):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.blocks = nn.Sequential(
            *(
                ResidualBlock(
                    out_channels,
                    probability,
                    attention=attention and index == len(drop_probabilities) - 1,
                )
                for index, probability in enumerate(drop_probabilities)
            )
        )

    def forward(self, x):
        x = self.project(x)
        pooled = 0.75 * F.max_pool2d(x, 2) + 0.25 * F.avg_pool2d(x, 2)
        return self.blocks(F.gelu(self.norm(pooled)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2, padding=1, bias=True)
        nn.init.zeros_(self.whiten.bias)
        self.learned_stem = nn.Conv2d(3, 24, kernel_size=2, padding=1, bias=False)
        self.stem_norm = nn.BatchNorm2d(24)

        self.stage1 = Stage(48, 96, (0.0, 0.02))
        self.stage2 = Stage(96, 224, (0.02, 0.05), attention=True)
        self.stage3 = Stage(224, 448, (0.07, 0.10), attention=True)

        features = 224 + 2 * 448
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.10),
            nn.Linear(features, 10),
        )

    def forward(self, x):
        whitened = self.whiten(x)
        learned = self.stem_norm(self.learned_stem(x))
        stem = F.gelu(torch.cat((whitened, learned), dim=1))
        intermediate = self.stage2(self.stage1(stem))
        final = self.stage3(intermediate)
        features = torch.cat(
            (
                intermediate.mean(dim=(2, 3)),
                final.mean(dim=(2, 3)),
                final.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)