"""Depthwise-separable classifier with structured channel pruning."""
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                padding=kernel_size // 2, groups=groups, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def fuse(self):
        self[0] = fuse_conv_bn_eval(self[0], self[1])
        self[1] = nn.Identity()

class CNN(nn.Module):
    def __init__(self, middle=20, final=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 1, bias=False),
            ConvNormAct(12, 12, 3, groups=12),
            nn.MaxPool2d(2),
            ConvNormAct(12, 12, 3, groups=12),
            ConvNormAct(12, middle, 1),
            nn.MaxPool2d(2),
            ConvNormAct(middle, middle, 3, groups=middle),
            nn.Conv2d(middle, 8, 1, bias=False),
            ConvNormAct(8, final, 1),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 1))
        self.classifier = nn.Linear(final * 2, 10)

    def forward(self, x):
        logits = self.classifier(self.pool(self.features(x)).flatten(1))
        if self.classifier.out_features == 9:
            logits = torch.cat((logits, torch.zeros_like(logits[:, :1])), dim=1)
        return logits

    @torch.no_grad()
    def prune_channels(self, middle=16, final=14):
        source = self.state_dict()
        reduce_weight = self.features[7].weight
        middle_score = reduce_weight.square().sum(dim=(0, 2, 3)).sqrt()
        middle_score *= self.features[6][1].weight.abs()
        middle_indices = middle_score.topk(middle).indices.sort().values

        head = self.classifier.weight.reshape(10, -1, 2)
        centered_head = head - head.mean(dim=0, keepdim=True)
        final_score = centered_head.square().sum(dim=(0, 2)).sqrt()
        final_score *= self.features[8][1].weight.abs()
        final_indices = final_score.topk(final).indices.sort().values

        for block, indices in ((4, middle_indices), (6, middle_indices), (8, final_indices)):
            prefix = f"features.{block}"
            key = f"{prefix}.0.weight"
            source[key] = source[key].index_select(0, indices)
            for field in ("weight", "bias", "running_mean", "running_var"):
                key = f"{prefix}.1.{field}"
                source[key] = source[key].index_select(0, indices)
        source["features.7.weight"] = reduce_weight.index_select(1, middle_indices)
        source["classifier.weight"] = head.index_select(1, final_indices).flatten(1)

        compact = CNN(middle=middle, final=final).to(reduce_weight)
        compact.load_state_dict(source)
        return compact.train(self.training)

    @torch.no_grad()
    def fuse_for_inference(self):
        self.eval()
        for layer in self.features:
            if isinstance(layer, ConvNormAct):
                layer.fuse()

        # Store the first nine class scores relative to the last class.
        weight = self.classifier.weight
        bias = self.classifier.bias
        compact = nn.Linear(
            self.classifier.in_features, 9, device=weight.device, dtype=weight.dtype,
        )
        compact.weight.copy_(weight[:-1] - weight[-1:])
        compact.bias.copy_(bias[:-1] - bias[-1:])
        self.classifier = compact.train(False)
        return self