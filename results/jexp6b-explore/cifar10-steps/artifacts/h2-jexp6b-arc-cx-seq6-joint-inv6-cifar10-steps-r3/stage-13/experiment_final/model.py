"""CIFAR-10 classifier with a fixed 5×5 whitening stem and multiscale pooling."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, x):
        x = self.down(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("whitening", torch.empty(96, 3, 5, 5))
        self.low = Block(96, 64)
        self.mid = Block(64, 128)
        self.high = Block(128, 256)
        self.classifier = nn.Linear(8 * (64 + 128 + 256), 10)

    @staticmethod
    def pool_features(x):
        mean = F.adaptive_avg_pool2d(x, 2).flatten(1).float()
        peak = F.adaptive_max_pool2d(x, 2).flatten(1).float()
        mean = F.layer_norm(mean, (mean.shape[1],))
        peak = F.layer_norm(peak, (peak.shape[1],))
        return torch.cat((mean, peak), dim=1)

    @torch.no_grad()
    def fit_whitening(self, images):
        cross = torch.zeros(75, 75, device=images.device)
        total = torch.zeros(75, device=images.device)
        count = 0
        for batch in images.split(256):
            batch = batch.float().mul_(2.0 / 255).sub_(1.0)
            patches = F.unfold(batch, kernel_size=5, stride=2)
            patches = patches.transpose(1, 2).reshape(-1, 75)
            cross.addmm_(patches.T, patches)
            total.add_(patches.sum(dim=0))
            count += patches.shape[0]
        mean = total / count
        covariance = cross / count - torch.outer(mean, mean)
        values, vectors = torch.linalg.eigh(covariance.cpu())
        # Keep the 48 highest-variance directions before whitening.
        scales = (values[-48:].clamp_min(0) + 0.005).rsqrt()
        filters = (vectors[:, -48:].T * scales[:, None]).reshape(48, 3, 5, 5)
        self.whitening.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening, padding=1))
        low = self.low(x)
        mid = self.mid(low)
        high = self.high(mid)
        pooled = torch.cat(
            (self.pool_features(low), self.pool_features(mid), self.pool_features(high)),
            dim=1,
        )
        return self.classifier(pooled)