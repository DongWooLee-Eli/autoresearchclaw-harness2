import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

def factor_projection(weight):
    """Express a full-row-rank projection in the basis of selected input columns."""
    matrix = weight.detach().to(device="cpu", dtype=torch.float64)
    residual = matrix.clone()
    pivots = []
    remaining = list(range(matrix.shape[1]))
    tolerance = 1e-8 * matrix.norm().item()

    for _ in range(matrix.shape[0]):
        norms = residual[:, remaining].norm(dim=0)
        index = norms.argmax().item()
        norm = norms[index].item()
        if norm <= tolerance:
            return None
        pivot = remaining.pop(index)
        pivots.append(pivot)
        direction = residual[:, pivot] / norm
        residual -= direction[:, None] * (direction @ residual)

    basis = matrix[:, pivots]
    coefficients = torch.linalg.solve(basis, matrix[:, remaining])
    return tuple(pivots), tuple(remaining), basis, coefficients

class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.residual = in_channels == out_channels
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, groups=2 if self.residual else 1, bias=False
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        features = self.norm(self.pointwise(self.depthwise(x)))
        if self.residual:
            features = features + x
        return self.activation(features)

    def fold_batch_norm(self):
        if isinstance(self.norm, nn.BatchNorm2d):
            self.pointwise = fuse_conv_bn_eval(self.pointwise, self.norm)
            self.norm = nn.Identity()

class HorizontalProjection(nn.Module):
    """Route selected RGB taps directly and learn only the remaining tap weights."""

    def __init__(self, pivots, remaining, weight):
        super().__init__()
        self.pivot_taps = tuple(divmod(index, 3) for index in pivots)
        self.mixed_taps = tuple(divmod(index, 3) for index in remaining)
        self.weight = nn.Parameter(weight[:, :, None, None].contiguous())

    def forward(self, x):
        width = x.shape[-1]
        padded = F.pad(x, (1, 1, 0, 0))
        direct = torch.cat(
            [padded[:, c : c + 1, :, tap : tap + width] for c, tap in self.pivot_taps],
            dim=1,
        )
        mixed = torch.cat(
            [padded[:, c : c + 1, :, tap : tap + width] for c, tap in self.mixed_taps],
            dim=1,
        )
        return direct + F.conv2d(mixed, self.weight)

class ContrastProjection(nn.Module):
    def __init__(self, pivots, remaining, weight):
        super().__init__()
        self.pivots = pivots
        self.remaining = remaining
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        channels = x.split(1, dim=1)
        direct = torch.cat([channels[index] for index in self.pivots], dim=1)
        mixed = torch.cat([channels[index] for index in self.remaining], dim=1)
        return direct + F.linear(mixed, self.weight)

class SpatialClassifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.project_contrast = nn.Linear(channels, 3, bias=False)
        self.readout = nn.Linear(channels + 3, 10)

    def forward(self, x):
        top, bottom = self.pool(x).squeeze(-1).unbind(dim=-1)
        mean = 0.5 * (top + bottom)
        contrast = self.project_contrast(0.5 * (top - bottom))
        logits = self.readout(torch.cat((mean, contrast), dim=1))
        if self.readout.out_features == 9:
            logits = F.pad(logits, (0, 1))
        return logits

    @torch.no_grad()
    def fuse_for_inference(self):
        if self.readout.out_features == 9:
            return

        weight = self.readout.weight
        bias = self.readout.bias
        relative = nn.Linear(
            self.readout.in_features, 9, device=weight.device, dtype=weight.dtype
        )
        relative.weight.copy_(weight[:-1] - weight[-1:])
        relative.bias.copy_(bias[:-1] - bias[-1:])

        projection = self.project_contrast.weight
        factorization = factor_projection(projection)
        if factorization is not None:
            pivots, remaining, basis, coefficients = factorization
            contrast_weights = relative.weight[:, -len(pivots):]
            contrast_weights.copy_(contrast_weights.cpu().double() @ basis)
            self.project_contrast = ContrastProjection(
                pivots, remaining, coefficients.to(projection)
            ).train(False)
        self.readout = relative.train(False)

class CNN(nn.Module):
    """Uses 1,225 parameter and buffer elements when both projections are full rank."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 4, (1, 3), padding=(0, 1), bias=False),
            nn.Conv2d(4, 8, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
        )
        self.features = nn.Sequential(
            SeparableConv(8, 8),
            nn.MaxPool2d(2),
            SeparableConv(8, 10),
            SeparableConv(10, 10),
            nn.MaxPool2d(2),
            SeparableConv(10, 14),
            SeparableConv(14, 14),
        )
        self.classifier = SpatialClassifier(14)

    def forward(self, x):
        return self.classifier(self.features(self.stem(x)))

    @torch.no_grad()
    def fuse_for_inference(self):
        self.train(False)
        if isinstance(self.stem[2], nn.BatchNorm2d):
            horizontal = self.stem[0]
            vertical = fuse_conv_bn_eval(self.stem[1], self.stem[2])
            factorization = factor_projection(horizontal.weight.flatten(1))
            if factorization is not None:
                pivots, remaining, basis, coefficients = factorization
                # Fold the horizontal change of basis into the vertical filters.
                vertical_weight = vertical.weight.cpu().double()
                vertical.weight.copy_(
                    torch.einsum("oihw,ij->ojhw", vertical_weight, basis)
                )
                self.stem[0] = HorizontalProjection(
                    pivots, remaining, coefficients.to(horizontal.weight)
                ).train(False)
            self.stem[1] = vertical
            self.stem[2] = nn.Identity()

        for layer in self.features:
            if isinstance(layer, SeparableConv):
                layer.fold_batch_norm()
        self.classifier.fuse_for_inference()