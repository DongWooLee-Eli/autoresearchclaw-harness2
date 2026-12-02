import torch
import torch.nn as nn
import torch.nn.functional as F

def stage(in_channels, out_channels, refine=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    ]
    if refine:
        layers.extend([
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        ])
    return nn.Sequential(*layers)

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        self.register_buffer("whitening_filters", whitening_filters)
        self.features = nn.Sequential(
            stage(24, 48),
            stage(48, 96, refine=True),
            stage(96, 128, refine=True),
        )
        self.classifier = nn.Linear(5 * 128, 10)
        self.mid_classifier = nn.Linear(4 * 96, 10, bias=False)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening_filters, padding=1))
        early, middle, late = self.features
        mid = middle(early(x))
        mid_spatial = F.avg_pool2d(mid, 4).flatten(1)
        x = late(mid)
        spatial = F.avg_pool2d(x, 2).flatten(1)
        pooled = torch.cat((spatial, x.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled) + 0.5 * self.mid_classifier(mid_spatial)