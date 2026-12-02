"""Train once on the fixed CIFAR-10 subset and report steps to 50%."""

import json
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(self.refine(x) + x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten_wide = nn.Conv2d(3, 54, 3, padding=1)
        self.whiten.requires_grad_(False)
        self.whiten_wide.requires_grad_(False)
        self.features = nn.Sequential(
            ConvBlock(78, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 192),
        )
        self.classifier = nn.Linear(192 * 2 * 2 * 2, 10, bias=False)
        self.early_classifier = nn.Linear(64 * 4 * 4, 10, bias=False)
        self.middle_classifier = nn.Linear(128 * 2 * 2, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        for stem in (self.whiten, self.whiten_wide):
            size = stem.kernel_size[0]
            patches = images.unfold(2, size, 4).unfold(3, size, 4)
            patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3 * size**2)
            patches = patches.double()
            mean = patches.mean(dim=0)
            patches = patches - mean
            covariance = (patches.T @ patches) / patches.size(0)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
            scales = (eigenvalues.clamp_min(0) + 0.005).rsqrt()
            filters = eigenvectors.T * scales[:, None]
            filters = torch.cat((filters, -filters)).to(images.device)
            stem.weight.copy_(filters.reshape_as(stem.weight))
            stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        small = self.whiten(x)[:, :, :32, :32]
        wide = self.whiten_wide(x)
        stem = torch.cat((small, wide), dim=1)
        early = self.features[0](F.gelu(stem))
        middle = self.features[1](early)
        late = self.features[2](middle)

        early_grid = F.avg_pool2d(early, 4).flatten(1)
        middle_grid = F.avg_pool2d(middle, 4).flatten(1)
        avg = F.avg_pool2d(late, 2).flatten(1)
        peak = F.max_pool2d(late, 2).flatten(1)

        logits = self.classifier(torch.cat((avg, peak), dim=1)) * 0.25
        logits = logits + self.early_classifier(early_grid) * 0.125
        return logits + self.middle_classifier(middle_grid) * 0.125

def cache_subset(full, indices, device):
    images = torch.from_numpy(full.data[indices]).to(device).float()
    images = images.mul_(1 / 255).permute(0, 3, 1, 2)
    labels = torch.tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images, labels

def augment(images, translate):
    batch_size = images.size(0)
    device = images.device
    axis = torch.arange(32, device=device)
    flip = torch.rand((batch_size, 1), device=device) < 0.5
    columns = torch.where(flip, 31 - axis, axis)
    rows = axis.expand(batch_size, -1)
    if translate:
        offsets = torch.randint(-2, 3, (2, batch_size, 1), device=device)
        rows = rows + offsets[0]
        columns = columns + offsets[1]
        rows = 31 - (31 - rows.abs()).abs()
        columns = 31 - (31 - columns.abs()).abs()
    batch = torch.arange(batch_size, device=device)[:, None, None]
    images = images.permute(0, 2, 3, 1)
    return images[batch, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)

def stratified_batches(labels, batch_size):
    # Shuffle within each class, then distribute the class groups round-robin.
    count = math.ceil(labels.numel() / batch_size)
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    order = torch.randperm(count).tolist()
    for offset in order:
        yield grouped[offset::count]

def learning_rate(step):
    if step <= 8:
        return 0.0025 * (0.2 + 0.8 * step / 8)
    progress = min((step - 8) / 320, 1.0)
    return 0.00035 + 0.00215 * (1 + math.cos(math.pi * progress)) / 2

@torch.no_grad()
def calibrate_batch_norm(model, norms, images, amp):
    # Refresh statistics for the current averaged weights using only training images.
    for norm in norms:
        norm.reset_running_stats()
        norm.train(True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for batch in images.split(256):
            model(batch)
    model.train(False)

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("This experiment requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = cache_subset(full, train.indices, device)
    val_images, val_labels = cache_subset(full, val.indices, device)

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    averaged = deepcopy(model).train(False).requires_grad_(False)
    norms = [module for module in averaged.modules() if isinstance(module, nn.BatchNorm2d)]
    for norm in norms:
        norm.momentum = None
    calibration_images = torch.cat((train_images[:512], train_images[:512].flip((3,))))
    calibration_images = calibration_images.contiguous(memory_format=torch.channels_last)
    live_params = [
        param.detach() for param in model.parameters() if param.requires_grad
    ]
    avg_params = [
        target
        for source, target in zip(model.parameters(), averaged.parameters())
        if source.requires_grad
    ]
    heads = (model.classifier, model.early_classifier, model.middle_classifier)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters()},
            {"params": [head.weight for head in heads]},
        ],
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=amp,
    )

    steps = 0
    reached = None
    val_acc = 0.0
    max_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for epoch in range(EPOCHS):
        for indices in stratified_batches(train_labels, BATCH_SIZE):
            x = augment(train_images[indices], translate=epoch > 0)
            y = train_labels[indices]
            lr = learning_rate(steps + 1)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = 1.5 * lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(avg_params, live_params, max(0.15, 1.0 / steps))

            if 26 <= steps <= 85 or (steps > 85 and steps % 12 == 0) or steps == max_steps:
                calibrate_batch_norm(averaged, norms, calibration_images, amp)
                val_acc = accuracy(averaged, val_images, val_labels, amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()