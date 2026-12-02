"""Compact CIFAR-10 classifier with a training-set whitening stem."""
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def whitening_filters(images):
    """Fit a regularized whitening transform to 2x2 training patches."""
    mean = torch.zeros(12, device=images.device)
    gram = torch.zeros(12, 12, device=images.device)
    count = 0
    for batch in images.split(256):
        pixels = batch.float().div_(127.5).sub_(1)
        patches = F.pixel_unshuffle(pixels, 2)
        patches = patches.permute(0, 2, 3, 1).reshape(-1, 12)
        mean += patches.sum(dim=0)
        gram += patches.T @ patches
        count += patches.size(0)
    mean /= count
    covariance = gram / count - torch.outer(mean, mean)
    values, vectors = torch.linalg.eigh(covariance.cpu())
    filters = vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters)).to(images.device)

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2, ceil_mode=True),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.register_buffer("whitening", filters)
        self.features = nn.Sequential(
            conv_block(24, 64),
            conv_block(64, 128),
            conv_block(128, 192),
        )
        self.classifier = nn.Linear(384, 10, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.01)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening))
        x = self.features(x)
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled)