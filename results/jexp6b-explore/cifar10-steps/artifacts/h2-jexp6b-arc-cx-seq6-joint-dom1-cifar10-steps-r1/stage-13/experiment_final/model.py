import torch
import torch.nn as nn
import torch.nn.functional as F

def whitening_filters(images):
    # Fit a fixed 2-by-2 patch transform on the training split.
    patches = F.unfold(images, kernel_size=2, stride=4)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    centered = patches - patches.mean(dim=0)
    covariance = centered.T @ centered / (centered.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )

class CNN(nn.Module):
    def __init__(self, train_images):
        super().__init__()
        self.register_buffer("whitening", whitening_filters(train_images))
        self.features = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 128),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, images):
        whitened = F.gelu(F.conv2d(images, self.whitening))
        return self.classifier(self.features(whitened))