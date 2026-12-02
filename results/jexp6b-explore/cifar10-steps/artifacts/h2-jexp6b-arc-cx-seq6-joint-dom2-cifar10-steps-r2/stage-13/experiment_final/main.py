"""Train once and score the first full validation accuracy of at least 50%."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET = 0.50

def inputs(images):
    return images.permute(0, 3, 1, 2).float().mul_(2 / 255).sub_(1)

@torch.no_grad()
def whitening_filters(images):
    """Estimate a regularized whitening transform from training images."""
    moments = torch.zeros(12, 12, device=images.device)
    total = torch.zeros(12, device=images.device)
    count = 0
    for batch in images.split(256):
        patches = F.unfold(inputs(batch).contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        moments.addmm_(patches.T, patches)
        total.add_(patches.sum(0))
        count += patches.size(0)

    mean = total / count
    values, vectors = torch.linalg.eigh((moments / count - mean.outer(mean)).cpu())
    filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
    filters = torch.cat((filters, -filters))
    bias = -(filters @ mean.cpu())
    return filters.reshape(24, 3, 2, 2), bias

def stage(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.MaxPool2d(2),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.15),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self, filters, bias):
        super().__init__()
        self.register_buffer("filters", filters)
        self.register_buffer("bias", bias)
        self.low = stage(24, 48)
        self.mid = stage(48, 96)
        self.high = stage(96, 128)
        self.head = nn.Linear(4 * 96 + 128, 10)
        with torch.no_grad():
            self.head.weight.mul_(0.5)
            self.head.bias.zero_()

    def forward(self, x, auxiliary=False):
        x = F.gelu(F.conv2d(x, self.filters, self.bias))
        middle = self.mid(self.low(x))
        deep = self.high(middle)
        spatial = F.adaptive_avg_pool2d(middle, 2).flatten(1)
        pooled = deep.amax(dim=(2, 3))
        logits = self.head(torch.cat((spatial, pooled), dim=1))
        if auxiliary:
            # Train the same classifier weights that read the middle features.
            middle_logits = F.linear(spatial, self.head.weight[:, :spatial.size(1)])
            return logits, middle_logits
        return logits

def augment(images, axis):
    n = images.size(0)
    offsets = torch.randint(-2, 3, (2, n, 1), device=images.device)
    flip = torch.rand((n, 1), device=images.device) < 0.5
    rows = axis + offsets[0]
    cols = torch.where(flip, 31 - axis, axis) + offsets[1]
    rows = torch.minimum(rows.abs(), 62 - rows)
    cols = torch.minimum(cols.abs(), 62 - cols)
    batch = torch.arange(n, device=images.device)
    return images[batch[:, None, None], rows[:, :, None], cols[:, None, :]]

@torch.no_grad()
def accuracy(model, images, targets):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for batch, y in zip(images.split(512), targets.split(512)):
            x = inputs(batch)
            flipped = x.flip((3,)).contiguous(memory_format=torch.channels_last)
            logits = model(x).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / targets.numel()

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_images = images[train.indices].to(device)
    train_labels = labels[train.indices].to(device)
    val_images = images[val.indices].to(device)
    val_labels = labels[val.indices].to(device)

    filters, bias = whitening_filters(train_images)
    model = CNN(filters, bias).to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).train(False).requires_grad_(False)
    source_parameters = list(model.parameters())
    average_parameters = list(averaged.parameters())
    source_stats = [b for name, b in model.named_buffers() if "running_" in name]
    average_stats = [b for name, b in averaged.named_buffers() if "running_" in name]

    optimizer = torch.optim.AdamW(
        source_parameters,
        lr=0.0025,
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    axis = torch.arange(32, device=device)
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    step, next_check = 0, 40

    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            step += 1
            ramp = min(step / 8, 1.0)
            optimizer.param_groups[0]["lr"] = ramp * (
                0.0003 + 0.0022 * math.exp(-max(step - 20, 0) / 200)
            )

            x = inputs(augment(train_images[indices], axis))
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits, middle_logits = model(x, auxiliary=True)
            loss = F.cross_entropy(logits.float(), y)
            loss = loss + 0.35 * F.cross_entropy(middle_logits.float(), y)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(1 / step, 0.15)
                torch._foreach_lerp_(average_parameters, source_parameters, weight)
                torch._foreach_copy_(average_stats, source_stats)

            if step == next_check or step == total_steps:
                val_acc = accuracy(averaged, val_images, val_labels)
                if val_acc >= TARGET:
                    print(f"val_acc: {val_acc:.4f}")
                    print(f"steps: {step}")
                    return
                if step < 100:
                    next_check = step + (1 if step >= 48 or val_acc >= 0.45 else 2)
                else:
                    next_check = step + (4 if val_acc >= 0.47 else 10)

    print(f"val_acc: {val_acc:.4f}")
    print("steps: 1000000000")

if __name__ == "__main__":
    main()