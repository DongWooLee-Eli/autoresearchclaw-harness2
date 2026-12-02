import torch
from torch import nn
from torch.nn import functional as F

def conv_norm(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            conv_norm(in_channels, out_channels, stride=stride),
            nn.SiLU(inplace=True),
            conv_norm(out_channels, out_channels),
        )
        self.skip = (
            conv_norm(in_channels, out_channels, kernel_size=1, stride=stride)
            if stride != 1 or in_channels != out_channels else nn.Identity()
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.branch(x) + self.skip(x))

class SpatialAttention(nn.Module):
    """Let each location gather context from the whole feature map."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.projection = nn.Linear(channels, channels)
        self.residual_scale = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = (x + self.position(x)).flatten(2).transpose(1, 2).contiguous()
        qkv = self.qkv(self.norm(tokens))
        qkv = qkv.reshape(batch, height * width, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch, height * width, channels)
        update = self.projection(attended)
        update = update * self.residual_scale.to(update.dtype)
        return x + update.transpose(1, 2).reshape_as(x)

class SpatialClassifier(nn.Module):
    """Pool complementary regions of the 8x8 feature map."""

    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(ResidualBlock(160, 128), ResidualBlock(128, 128))
        self.region_scores = nn.Conv2d(128, 4, 1)
        self.classifier = nn.Sequential(
            nn.Linear(4 * 128, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(192, 10),
        )

    def forward(self, x):
        features = self.refine(x)
        weights = self.region_scores(features).float().flatten(2).softmax(dim=-1)
        regions = weights.to(features.dtype) @ features.flatten(2).transpose(1, 2)
        return self.classifier(regions.flatten(1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_norm(3, 32),
            nn.SiLU(inplace=True),
            conv_norm(32, 48),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fine = nn.Sequential(ResidualBlock(48, 96), ResidualBlock(96, 96))
        self.middle = nn.Sequential(
            ResidualBlock(96, 160, 2),
            ResidualBlock(160, 160),
            SpatialAttention(160, heads=5),
            ResidualBlock(160, 160),
            SpatialAttention(160, heads=5),
        )
        self.coarse = nn.Sequential(
            ResidualBlock(160, 288, 2),
            ResidualBlock(288, 288),
            ResidualBlock(288, 288),
        )
        self.texture_projection = nn.Conv2d(160, 24, 1, bias=False)
        rows, cols = torch.triu_indices(24, 24, offset=1)
        self.register_buffer("texture_rows", rows)
        self.register_buffer("texture_cols", cols)
        self.head = nn.Sequential(
            nn.Linear(2 * (96 + 160 + 288) + rows.numel(), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 10),
        )
        self.spatial_classifier = SpatialClassifier()

    def forward(self, x, return_heads=False):
        fine = self.fine(self.stem(x))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        pooled = []
        for level in (fine, middle, coarse):
            level = level.float()
            mean = level.mean(dim=(2, 3))
            mean_square = level.square().mean(dim=(2, 3))
            std = (mean_square - mean.square()).clamp_min(1e-6).sqrt()
            pooled.extend((mean, std))
        texture = self.texture_projection(middle).float().flatten(2)
        centered = texture - texture.mean(dim=2, keepdim=True)
        normalized = F.normalize(centered, dim=2, eps=1e-4)
        correlation = normalized @ normalized.transpose(1, 2)
        pooled.append(correlation[:, self.texture_rows, self.texture_cols].float())
        primary = self.head(torch.cat(pooled, dim=1))
        spatial = self.spatial_classifier(middle)
        if return_heads:
            return primary, spatial
        return torch.lerp(primary.float(), spatial.float(), 0.25)