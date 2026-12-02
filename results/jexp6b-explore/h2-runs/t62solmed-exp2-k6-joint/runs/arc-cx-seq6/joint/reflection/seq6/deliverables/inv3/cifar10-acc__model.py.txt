"""Wide residual network for CIFAR-10 with a whitened input stem."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv(channels, channels),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            conv(channels, channels),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return F.gelu(x + self.branch(x))

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()
        self.down = nn.Sequential(
            conv(in_channels, out_channels),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, x):
        return self.blocks(self.down(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=False)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            Stage(24, 96, depth=1),
            Stage(96, 192, depth=2),
            Stage(192, 384, depth=2),
        )
        self.head = nn.Linear(768, 10)

    @torch.no_grad()
    def initialize_stem(self, train_images):
        # Estimate RGB patch covariance from a spatial grid on every training image.
        patches = F.unfold(train_images, kernel_size=2, stride=8)
        patches = patches.transpose(1, 2).reshape(-1, 12).cpu().double()
        patches -= patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = self.features(x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.head(pooled)