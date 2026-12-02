import torch
from torch import nn
from torch.nn import functional as F

class ConvStage(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.projection = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(outputs, momentum=0.15)
        self.refine = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(outputs, momentum=0.15)
        nn.init.constant_(self.refine_norm.weight, 0.25)

    def forward(self, x):
        projected = self.norm(self.pool(self.projection(x)))
        residual = self.refine_norm(self.refine(F.gelu(projected)))
        return F.gelu(projected + residual)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3)
        self.stem.weight.requires_grad_(False)
        nn.init.zeros_(self.stem.bias)

        self.blocks = nn.ModuleList([
            ConvStage(54, 48),
            ConvStage(48, 96),
            ConvStage(96, 128),
        ])
        self.head = nn.Linear(256, 10)
        self.spatial_head = nn.Sequential(nn.LayerNorm(576), nn.Linear(576, 10))
        detail_size = 48 * 16 + (48 + 96) * 4
        self.detail_head = nn.Sequential(nn.LayerNorm(detail_size), nn.Linear(detail_size, 10))
        nn.init.zeros_(self.detail_head[-1].weight)
        nn.init.zeros_(self.detail_head[-1].bias)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images, kernel_size=3, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches -= patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = filters.reshape(27, 3, 3, 3)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = F.gelu(self.stem(x))
        early = self.blocks[0](x)
        middle = self.blocks[1](early)
        late = self.blocks[2](middle)
        global_features = torch.cat((late.mean(dim=(2, 3)), late.amax(dim=(2, 3))), dim=1)
        spatial_features = torch.cat((
            F.adaptive_avg_pool2d(early, 2).flatten(1),
            F.adaptive_avg_pool2d(middle, 2).flatten(1),
        ), dim=1)
        detail_features = torch.cat((
            F.adaptive_avg_pool2d(early, 4).flatten(1),
            F.adaptive_max_pool2d(early, 2).flatten(1),
            F.adaptive_max_pool2d(middle, 2).flatten(1),
        ), dim=1)
        return (
            self.head(global_features)
            + 0.5 * self.spatial_head(spatial_features)
            + 0.35 * self.detail_head(detail_features)
        )