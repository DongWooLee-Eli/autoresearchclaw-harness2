"""Use a five-channel residual bottleneck and a dense spatial classifier."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

def separable_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        ),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class UnitCenterDepthwise(nn.Module):
    """Store eight coefficients per filter and insert a fixed unit center."""

    def __init__(self, coefficients):
        super().__init__()
        self.coefficients = nn.Parameter(coefficients)

    def forward(self, x):
        first_half = F.pad(self.coefficients[:, :4], (0, 1), value=1.0)
        filters = torch.cat((first_half, self.coefficients[:, 4:]), dim=1)
        filters = filters.reshape(-1, 1, 3, 3)
        return F.conv2d(x, filters, padding=1, groups=self.coefficients.size(0))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            separable_conv(8, 10),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            separable_conv(10, 16),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            separable_conv(16, 5),
            nn.SiLU(inplace=True),
            nn.Conv2d(5, 16, 1, bias=False),
            nn.BatchNorm2d(16),
        )
        self.activation = nn.SiLU(inplace=True)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.activation(x + self.refine(x))
        return self.classifier(x)

    @torch.no_grad()
    def fuse_for_inference(self):
        """Fold normalization and remove redundant filter and logit coefficients."""
        if self.training:
            raise RuntimeError("Switch to inference mode before converting the model.")

        for block in list(self.modules()):
            if isinstance(block, nn.Sequential):
                for index in range(len(block) - 1):
                    conv, norm = block[index], block[index + 1]
                    if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                        block[index] = fuse_conv_bn_eval(conv, norm)
                        block[index + 1] = nn.Identity()

        for block in (self.features[4], self.features[7], self.refine[0]):
            depthwise, pointwise = block[0], block[1]
            if isinstance(depthwise, UnitCenterDepthwise):
                continue
            filters = depthwise.weight.flatten(1)
            centers = filters[:, 4:5]
            if torch.any(centers.abs() < 1e-6).item():
                continue

            coefficients = torch.cat((filters[:, :4], filters[:, 5:]), dim=1)
            block[0] = UnitCenterDepthwise(coefficients / centers).train(False)
            pointwise.weight.mul_(centers.reshape(1, -1, 1, 1))

        head = self.classifier[2]
        if head.out_features == 10:
            relative_head = nn.Linear(
                head.in_features, 9, device=head.weight.device, dtype=head.weight.dtype
            )
            relative_head.weight.copy_(head.weight[:-1] - head.weight[-1:])
            relative_head.bias.copy_(head.bias[:-1] - head.bias[-1:])
            self.classifier[2] = relative_head.train(False)
            self.classifier.append(nn.ConstantPad1d((0, 1), 0.0).train(False))