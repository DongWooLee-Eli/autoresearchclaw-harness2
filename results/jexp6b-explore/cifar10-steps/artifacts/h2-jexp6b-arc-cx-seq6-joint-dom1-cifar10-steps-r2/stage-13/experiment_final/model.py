import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, whitening):
        super().__init__()
        self.register_buffer("whitening", whitening)
        self.features = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(12, 48, 3, padding=1, bias=False),
                nn.BatchNorm2d(48, momentum=0.15),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(48, 96, 3, padding=1, bias=False),
                nn.BatchNorm2d(96, momentum=0.15),
                nn.GELU(),
                nn.MaxPool2d(2),
            ),
            nn.Sequential(
                nn.Conv2d(96, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128, momentum=0.15),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(2),
                nn.Flatten(),
                nn.Linear(128 * 4, 10),
            ),
        ])
        self.intermediate_head = nn.Linear(96 * 4, 10, bias=False)
        nn.init.zeros_(self.intermediate_head.weight)

    def forward(self, x):
        intermediate = self.features[0](F.conv2d(x, self.whitening))
        pooled = F.adaptive_avg_pool2d(intermediate, 2).flatten(1)
        return self.features[1](intermediate) + self.intermediate_head(pooled)