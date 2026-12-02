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

class OrientationPooledStem(nn.Module):
    """Share each texture filter across the eight symmetries of a square."""

    def __init__(self, filters=16):
        super().__init__()
        self.filters = filters
        self.weight = nn.Parameter(torch.empty(filters, 3, 5, 5))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.norm = nn.BatchNorm2d(2 * filters)

    def forward(self, x):
        kernels = []
        for turns in range(4):
            rotated = self.weight.rot90(turns, dims=(-2, -1))
            kernels.extend((rotated, rotated.flip(-1)))
        responses = F.conv2d(x, torch.cat(kernels), padding=2)
        responses = responses.unflatten(1, (8, self.filters))
        strongest = responses.amax(dim=1)
        average = responses.mean(dim=1)
        return F.silu(self.norm(torch.cat((strongest, average), dim=1)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_norm(3, 32),
            nn.SiLU(inplace=True),
            conv_norm(32, 32),
            nn.SiLU(inplace=True),
        )
        self.texture_stem = OrientationPooledStem()
        self.fine = nn.Sequential(ResidualBlock(64, 80), ResidualBlock(80, 80))
        self.middle = nn.Sequential(
            ResidualBlock(80, 128, 2),
            ResidualBlock(128, 128),
            SpatialAttention(128),
            ResidualBlock(128, 128),
            SpatialAttention(128),
        )
        self.coarse = nn.Sequential(ResidualBlock(128, 224, 2), ResidualBlock(224, 224))
        self.head = nn.Sequential(
            nn.Linear(2 * (80 + 128 + 224), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        stem = torch.cat((self.stem(x), self.texture_stem(x)), dim=1)
        fine = self.fine(F.max_pool2d(stem, 2))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        pooled = []
        for level in (fine, middle, coarse):
            level = level.float()
            mean = level.mean(dim=(2, 3))
            mean_square = level.square().mean(dim=(2, 3))
            std = (mean_square - mean.square()).clamp_min(1e-6).sqrt()
            pooled.extend((mean, std))
        return self.head(torch.cat(pooled, dim=1))