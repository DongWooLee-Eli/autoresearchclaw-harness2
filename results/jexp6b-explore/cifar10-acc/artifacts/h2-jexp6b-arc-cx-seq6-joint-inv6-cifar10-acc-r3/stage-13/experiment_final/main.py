"""Train one CIFAR-10 classifier and report final validation accuracy."""

import copy
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.0018
EMA_RATE = 0.0125
PADDING = 4

def load_data(device):
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pixels = torch.from_numpy(full.data)
    targets = torch.tensor(full.targets)

    train_images = pixels[train.indices].to(device=device, dtype=torch.float32).div_(255)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images = pixels[val.indices].to(device=device, dtype=torch.float32).div_(255)
    val_images.sub_(mean).div_(std)
    return (
        train_images.permute(0, 3, 1, 2),
        targets[train.indices].to(device),
        val_images.permute(0, 3, 1, 2),
        targets[val.indices].to(device),
    )

def augment(padded, indices, grid, cutout):
    size = indices.numel()
    device = padded.device
    shifts = torch.randint(2 * PADDING + 1, (2, size, 1, 1), device=device)
    flip = torch.rand((size, 1, 1), device=device) < 0.5
    rows = grid[None, :, None]
    cols = grid[None, None, :]
    x = padded[
        indices[:, None, None],
        rows + shifts[0],
        torch.where(flip, 31 - cols, cols) + shifts[1],
    ]
    color_gain = torch.empty((size, 1, 1, 3), device=device).uniform_(0.85, 1.15)
    brightness = torch.empty((size, 1, 1, 1), device=device).uniform_(-0.20, 0.20)
    x.mul_(color_gain).add_(brightness)
    if cutout:
        centers = torch.randint(32, (2, size, 1, 1), device=device)
        mask = ((rows - centers[0]).abs() < 5) & ((cols - centers[1]).abs() < 5)
        x.masked_fill_(mask[..., None], 0.0)
    return x.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracies(model, images, labels, use_amp):
    model.eval()
    center_correct = torch.zeros((), device=images.device, dtype=torch.long)
    combined_correct = torch.zeros_like(center_correct)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            center = (model(x).float() + model(x.flip(3)).float()) * 0.5
            shifted = torch.zeros_like(center)
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
                view = padded[:, :, top:top + 32, left:left + 32]
                shifted += model(view).float() + model(view.flip(3)).float()
        combined = 0.5 * center + shifted / 16
        center_correct += (center.argmax(dim=1) == y).sum()
        combined_correct += (combined.argmax(dim=1) == y).sum()
    return center_correct.item() / labels.numel(), combined_correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train_x, train_y, val_x, val_y = load_data(device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    average = copy.deepcopy(model).requires_grad_(False)
    averaged = list(average.parameters()) + [
        b for b in average.buffers() if b.is_floating_point()
    ]
    tracked = list(model.parameters()) + [b for b in model.buffers() if b.is_floating_point()]
    opt = torch.optim.AdamW(
        [
            {"params": model.features.parameters()},
            {"params": model.classifier.parameters()},
            {"params": model.stem.parameters(), "weight_decay": 0.0, "lr_scale": 0.15},
        ],
        lr=PEAK_LR, weight_decay=0.02, fused=device.type == "cuda",
    )

    padded = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    grid = torch.arange(32, device=device)
    steps_per_epoch = math.ceil(train_y.numel() / BATCH_SIZE)
    warmup = steps_per_epoch // 2
    total_steps = EPOCHS * steps_per_epoch
    step = 0

    for epoch in range(EPOCHS):
        order = torch.randperm(train_y.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                scale = 0.1 + 0.9 * step / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                scale = 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2
            for group in opt.param_groups:
                group["lr"] = PEAK_LR * scale * group.get("lr_scale", 1.0)
            x = augment(padded, indices, grid, cutout=epoch >= 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_y[indices], label_smoothing=0.05)
            loss.backward()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(averaged, tracked, max(EMA_RATE, 1 / (step + 1)))
            step += 1

    _, train_acc = accuracies(average, train_x, train_y, use_amp)
    flip_acc, val_acc = accuracies(average, val_x, val_y, use_amp)
    print(f"train_accuracy: {train_acc:.4f}")
    print(f"flip_only_accuracy: {flip_acc:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()