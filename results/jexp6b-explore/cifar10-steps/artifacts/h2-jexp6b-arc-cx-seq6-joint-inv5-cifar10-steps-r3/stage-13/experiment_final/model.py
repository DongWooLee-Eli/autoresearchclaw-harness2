"""CIFAR-10 classifier with a fixed, training-derived whitening stem."""
import torch
from torch import nn
import torch.nn.functional as F

@torch.no_grad()
def whitening_filters(images):
    patches = F.unfold(images[:1024], kernel_size=2, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    mean = patches.mean(dim=0)
    centered = patches - mean
    covariance = centered.T @ centered / (len(centered) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    basis = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
    basis = torch.cat((basis, -basis))
    return basis.reshape(24, 3, 2, 2), -(basis @ mean)

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(self.refine(features) + features)

class CNN(nn.Module):
    def __init__(self, filters, bias):
        super().__init__()
        self.register_buffer("filters", filters)
        self.register_buffer("bias", bias)
        self.stage1 = Block(24, 48)
        self.stage2 = Block(48, 96)
        self.stage3 = Block(96, 128)
        self.classifier = nn.Linear(128, 10)
        spatial_features = 4 * (96 + 128)
        self.spatial_classifier = nn.Sequential(
            nn.LayerNorm(spatial_features, elementwise_affine=False),
            nn.Linear(spatial_features, 10, bias=False),
        )
        self.shallow_classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(16 * 48, elementwise_affine=False),
            nn.Linear(16 * 48, 10, bias=False),
        )
        self.texture_classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(16 * 48, elementwise_affine=False),
            nn.Linear(16 * 48, 10, bias=False),
        )
        nn.init.zeros_(self.texture_classifier[-1].weight)

    def forward(self, images, *, return_aux=False):
        images = F.gelu(F.conv2d(images, self.filters, self.bias))
        shallow = self.stage1(images)
        middle = self.stage2(shallow)
        deep = self.stage3(middle)
        spatial = torch.cat(
            (F.adaptive_avg_pool2d(middle, 2), F.adaptive_avg_pool2d(deep, 2)),
            dim=1,
        ).flatten(1)
        global_logits = self.classifier(deep.amax(dim=(2, 3)))
        spatial_logits = self.spatial_classifier(spatial)
        shallow = shallow.float()
        local_mean = F.adaptive_avg_pool2d(shallow, 4)
        local_second_moment = F.adaptive_avg_pool2d(shallow.square(), 4)
        local_std = (local_second_moment - local_mean.square()).clamp_min(1e-5).sqrt()
        shallow_logits = (
            self.shallow_classifier(local_mean) + 0.5 * self.texture_classifier(local_std)
        )
        logits = global_logits + 0.5 * spatial_logits + 0.35 * shallow_logits
        if return_aux:
            return logits, spatial_logits, shallow_logits
        return logits