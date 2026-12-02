"""CIFAR-10 classifier with a fixed whitening stem and two feature scales."""
import torch
from torch import nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, kernel_size=2)
        self.whiten.requires_grad_(False)
        self.features = nn.ModuleList([
            nn.Sequential(
                nn.GELU(),
                nn.Conv2d(24, 48, 3, padding=1, bias=False),
                nn.MaxPool2d(2, ceil_mode=True),
                nn.BatchNorm2d(48, momentum=0.2),
                nn.GELU(),
                nn.Conv2d(48, 96, 3, padding=1, bias=False),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(96, momentum=0.2),
                nn.GELU(),
            ),
            nn.Sequential(
                nn.Conv2d(96, 128, 3, padding=1, bias=False),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(128, momentum=0.2),
                nn.GELU(),
                nn.Conv2d(128, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128, momentum=0.2),
                nn.GELU(),
            ),
        ])
        self.mid_pool = nn.AvgPool2d(4)
        self.deep_pool = nn.AvgPool2d(2)
        self.classifier = nn.Linear((96 + 128) * 2 * 2, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = (centered.T @ centered) / centered.shape[0]
        variance, basis = torch.linalg.eigh(covariance.cpu())
        filters = (basis.T * (variance.clamp_min(0) + 0.005).rsqrt()[:, None])
        filters = torch.cat((filters, -filters)).to(images.device)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, images):
        mid = self.features[0](self.whiten(images))
        deep = self.features[1](mid)
        pooled = torch.cat((self.mid_pool(mid), self.deep_pool(deep)), dim=1)
        return self.classifier(pooled.flatten(1))