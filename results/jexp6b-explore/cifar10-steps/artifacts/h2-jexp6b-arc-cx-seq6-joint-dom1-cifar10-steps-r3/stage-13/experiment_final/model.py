import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        ),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = conv_block(channels, channels)

    def forward(self, x):
        return self.branch(x) + x

class CNN(nn.Module):
    def __init__(self, training_images):
        super().__init__()
        kernels, bias = self.whitening_filters(training_images)
        self.register_buffer("whitening_weight", kernels)
        self.register_buffer("whitening_bias", bias)

        self.features = nn.Sequential(
            conv_block(24, 64, stride=2),
            conv_block(64, 96),
            nn.MaxPool2d(2),
            conv_block(96, 128),
            ResidualBlock(128),
            nn.MaxPool2d(2),
            conv_block(128, 192),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Linear(192 * 2 * 2, 10)

    @staticmethod
    @torch.no_grad()
    def whitening_filters(images):
        patches = F.unfold(
            images.contiguous(memory_format=torch.contiguous_format),
            kernel_size=2,
            stride=2,
        )
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patch_mean = patches.mean(dim=0)
        patches.sub_(patch_mean)
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).to(images.device)
        bias = -(filters @ patch_mean)
        return filters.reshape(24, 3, 2, 2), bias

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening_weight, self.whitening_bias))
        return self.classifier(self.features(x).flatten(1))