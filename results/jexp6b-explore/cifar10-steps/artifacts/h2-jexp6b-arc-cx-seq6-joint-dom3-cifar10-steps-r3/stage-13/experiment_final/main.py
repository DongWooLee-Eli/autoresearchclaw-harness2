"""Train once on the fixed CIFAR-10 subset and stop at the validation target."""

import copy
import json
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
FAILURE_SCORE = 10**9

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels, momentum=0.15)

    def forward(self, x):
        skip = self.downsample(x)
        residual = self.norm(self.conv(skip))
        return F.gelu(residual + 0.5 * skip)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(24, 48),
            ConvBlock(48, 96),
            ConvBlock(96, 192),
        )
        self.classifier = nn.Linear(192, 10)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)
        self.context_classifier = nn.Linear(96 + 4 * 192, 10, bias=False)
        nn.init.zeros_(self.context_classifier.weight)
        self.texture_classifier = nn.Linear(2 * 48, 10, bias=False)
        nn.init.zeros_(self.texture_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        # Use one 2x2 patch per 4x4 tile of each training image.
        patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        patches = patches.float().div_(255).sub_(0.5)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        early = self.features[0](F.gelu(self.stem(x)))
        intermediate = self.features[1](early)
        x = self.features[2](intermediate)

        mean = x.mean(dim=(2, 3))
        global_features = 0.5 * (mean + x.amax(dim=(2, 3)))
        grid = F.adaptive_avg_pool2d(x, (2, 2))
        grid = grid - grid.mean(dim=(2, 3), keepdim=True)
        context = torch.cat((intermediate.mean(dim=(2, 3)), grid.flatten(1)), dim=1)
        variance, level = torch.var_mean(early.float(), dim=(2, 3), correction=0)
        texture = torch.cat((level, (variance + 1e-4).sqrt()), dim=1)
        logits = self.classifier(global_features) + 0.5 * self.context_classifier(context)
        return logits + 0.5 * self.texture_classifier(texture)

def subset_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device).permute(0, 3, 1, 2)
    labels = torch.as_tensor(dataset.targets)[indices].to(device)
    return images, labels

def inputs(images):
    return images.float().div_(255).sub_(0.5).contiguous(memory_format=torch.channels_last)

def lr_scale(step):
    if step <= 8:
        return 0.25 + 0.75 * step / 8
    progress = min(1.0, (step - 8) / 360)
    return 0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    correct = torch.zeros((), device=labels.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            x = inputs(x)
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    del full, train, val, _

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    average = copy.deepcopy(model).train(False).requires_grad_(False)
    kernels = [p for p in model.features.parameters() if p.ndim == 4]
    normalization = [p for p in model.features.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": kernels, "base_lr": 0.003, "weight_decay": 0.01},
            {"params": normalization, "base_lr": 0.008, "weight_decay": 0.0},
            {"params": [model.stem.bias], "base_lr": 0.012, "weight_decay": 0.0},
            {"params": model.classifier.parameters(), "base_lr": 0.006, "weight_decay": 0.0},
            {"params": model.context_classifier.parameters(), "base_lr": 0.004, "weight_decay": 0.01},
            {"params": model.texture_classifier.parameters(), "base_lr": 0.006, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.99),
        fused=True if device.type == "cuda" else None,
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    averaged_parameters = [
        target for source, target in zip(model.parameters(), average.parameters())
        if source.requires_grad
    ]
    buffers = list(zip(model.buffers(), average.buffers()))

    steps = 0
    val_acc = 0.0
    score = FAILURE_SCORE
    total_steps = EPOCHS * math.ceil(train_y.numel() / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = torch.randperm(train_y.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            x = train_x[indices]
            flip = torch.rand((indices.numel(), 1, 1, 1), device=device) < 0.5
            x = inputs(torch.where(flip, x.flip((3,)), x))
            y = train_y[indices]
            scale = lr_scale(steps + 1)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, parameters, max(0.12, 1 / steps))

            interval = 4 if steps <= 360 else 8
            if steps == total_steps or val_acc >= 0.47 or (
                steps >= 16 and steps % interval == 0
            ):
                with torch.no_grad():
                    for source, target in buffers:
                        target.copy_(source)
                val_acc = accuracy(average, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()