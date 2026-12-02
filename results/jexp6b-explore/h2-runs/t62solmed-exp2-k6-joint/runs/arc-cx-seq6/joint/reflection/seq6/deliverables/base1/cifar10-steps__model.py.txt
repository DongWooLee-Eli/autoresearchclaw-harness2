"""Compact convolutional classifier for 32-by-32 RGB images."""
import torch
import torch.nn as nn
import torch.nn.functional as F

STEM_BN_MOMENTUM = 0.2
STAGE_BN_MOMENTUM = 0.35

def conv(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv(3, 48, stride=2),
            nn.BatchNorm2d(48, momentum=STEM_BN_MOMENTUM),
            nn.GELU(),
        )
        self.stage1 = self.make_stage(48, 96)
        self.stage2 = self.make_stage(96, 128)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4, 10),
        )

    @staticmethod
    def make_stage(in_channels, out_channels):
        return nn.ModuleList([
            nn.Sequential(
                conv(in_channels, out_channels),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(out_channels, momentum=STAGE_BN_MOMENTUM),
                nn.GELU(),
            ),
            nn.Sequential(
                conv(out_channels, out_channels),
                nn.BatchNorm2d(out_channels, momentum=STAGE_BN_MOMENTUM),
            ),
        ])

    def forward(self, x):
        x = self.stem(x)
        for downsample, refine in (self.stage1, self.stage2):
            x = downsample(x)
            x = F.gelu(x + refine(x))
        return self.head(x)

    @torch.no_grad()
    def initialize_stem(self, images):
        """Precondition the random stem filters using the first training batch."""
        patches = F.unfold(images.float(), kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        floor = 0.15 * eigenvalues.mean()
        gains = (eigenvalues.clamp_min(0) + floor + 1e-5).pow(-0.25)
        transform = (eigenvectors * gains) @ eigenvectors.T
        weight = self.stem[0].weight
        original = weight.reshape(weight.shape[0], -1)
        filters = original @ transform
        filters = F.normalize(filters, dim=1) * original.norm(dim=1, keepdim=True)
        weight.copy_(filters.reshape_as(weight))