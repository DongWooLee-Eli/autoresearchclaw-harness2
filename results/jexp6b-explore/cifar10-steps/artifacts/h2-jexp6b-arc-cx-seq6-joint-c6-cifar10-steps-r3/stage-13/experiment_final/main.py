"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""

import json
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
PADDING = 2

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.down_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)

    def forward(self, images):
        residual = self.down_norm(F.max_pool2d(self.down(images), 2))
        refined = self.refine_norm(self.refine(F.gelu(residual)))
        return F.gelu(refined + 0.5 * residual)

def smooth_peak(features):
    # Log-mean-exp pools strong responses while spreading gradients across locations.
    spatial = features.float().flatten(2)
    temperature = 0.4
    return temperature * (
        torch.logsumexp(spatial / temperature, dim=2) - math.log(spatial.size(2))
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.requires_grad_(False)
        self.first = ConvGroup(24, 48)
        self.middle = ConvGroup(48, 96)
        self.last = ConvGroup(96, 128)
        self.classifier = nn.Linear(2 * (96 + 128), 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images[:1024].float(), kernel_size=2, stride=4)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, images):
        first = self.first(F.gelu(self.stem(images)))
        middle = self.middle(first)
        last = self.last(middle)
        pooled = torch.cat(
            (
                smooth_peak(middle),
                middle.mean(dim=(2, 3)),
                smooth_peak(last),
                last.mean(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(pooled).float()

def cache_subset(dataset, subset, device):
    pixels = torch.from_numpy(dataset.data)[subset.indices]
    images = pixels.to(device=device, dtype=torch.float32).mul_(2.0 / 255.0).sub_(1.0)
    targets = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images.permute(0, 3, 1, 2), targets

def augment(images, indices, rows, cols):
    batch_size = len(indices)
    device = images.device
    offsets = torch.randint(2 * PADDING + 1, (batch_size, 2, 1, 1), device=device)
    flip = torch.rand((batch_size, 1, 1), device=device) < 0.5
    crop_cols = torch.where(flip, 31 - cols, cols)
    crops = images[indices[:, None, None], rows + offsets[:, 0], crop_cols + offsets[:, 1]]
    return crops.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def update_average(average, model):
    for averaged, current in zip(average.parameters(), model.parameters()):
        if current.requires_grad:
            averaged.lerp_(current, 0.25)
    for averaged, current in zip(average.buffers(), model.buffers()):
        if current.is_floating_point():
            averaged.lerp_(current, 0.25)

@torch.inference_mode()
def accuracy(model, average, images, targets):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.int64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        for padded, labels in zip(images.split(256), targets.split(256)):
            center = padded[:, :, 1:-1, 1:-1].contiguous(memory_format=torch.channels_last)
            flipped = center.flip(-1)
            live = (model(center) + model(flipped)) * 0.5

            shifted_up = padded[:, :, :-2, 1:-1].contiguous(memory_format=torch.channels_last)
            shifted_down = padded[:, :, 2:, 1:-1].contiguous(memory_format=torch.channels_last)
            averaged = (
                average(center) + average(flipped)
                + average(shifted_up) + average(shifted_down.flip(-1))
            ) * 0.25
            logits = live * 0.65 + averaged * 0.35
            correct += (logits.argmax(dim=1) == labels).sum()
    model.train()
    return correct.item() / len(targets)

def learning_rate(step):
    peak = 0.0024
    if step <= 6:
        return peak * (0.25 + 0.75 * step / 6)
    if step <= 20:
        return peak
    if step <= 75:
        progress = (step - 20) / 55
        return 0.0012 + (peak - 0.0012) * (1.0 + math.cos(math.pi * progress)) / 2.0
    progress = min((step - 75) / 325, 1.0)
    return 0.00035 + 0.00085 * (1.0 + math.cos(math.pi * progress)) / 2.0

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = cache_subset(full, train, device)
    val_images, val_labels = cache_subset(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_images)
    average = deepcopy(model).requires_grad_(False)
    average.train(False)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate(1),
        betas=(0.85, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    axis = torch.arange(32, device=device)
    rows, cols = axis[None, :, None], axis[None, None, :]
    val_images = F.pad(val_images, (1,) * 4, mode="reflect")
    if device.type == "cuda":
        padded = padded.to(torch.bfloat16)
        val_images = val_images.to(torch.bfloat16)

    steps = 0
    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    reached = None
    next_validation = 35
    val_acc = 0.0
    for _ in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            inputs = augment(padded, indices, rows, cols)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs.is_cuda):
                loss = F.cross_entropy(model(inputs), train_labels[indices])
            loss.backward()
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.step()
            update_average(average, model)
            steps += 1

            if steps == next_validation or steps == total_steps:
                val_acc = accuracy(model, average, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                interval = 1 if 45 <= steps < 95 else 8 if steps >= 120 else 5
                next_validation = steps + interval
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()