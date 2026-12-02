"""Measure the optimizer step at which CIFAR-10 validation reaches 50%."""

import json
import math
from time import monotonic

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TARGET = 0.50

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data).index_select(0, indices)
    images = images.to(device=device, dtype=torch.float32).mul_(2 / 255).sub_(1)
    labels = torch.tensor(full.targets).index_select(0, indices).to(device)
    return images.permute(0, 3, 1, 2), labels

def augment(images):
    batch_size, _, height, width = images.shape
    device = images.device
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    shifts = torch.randint(5, (2, batch_size, 1, 1), device=device)
    rows = torch.arange(height, device=device)[None, :, None] + shifts[0]
    cols = torch.arange(width, device=device)[None, None, :]
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols) + shifts[1]
    batch = torch.arange(batch_size, device=device)[:, None, None]
    return padded[batch, rows, cols].permute(0, 3, 1, 2)

def stratified_order(class_indices):
    """Shuffle within each class and spread its examples across the epoch."""
    order = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        device = indices.device
        order.append(indices[torch.randperm(count, device=device)])
        phase = torch.rand((), device=device)
        positions.append((torch.arange(count, device=device) + phase) / max(count, 1))
    return torch.cat(order)[torch.cat(positions).argsort()]

def learning_rate(step):
    if step <= 6:
        return 0.0032 * (0.3 + 0.7 * step / 6)
    if step <= 48:
        progress = max(0.0, (step - 20) / 28)
        return 0.0014 + 0.0009 * (1 + math.cos(math.pi * progress))
    progress = min(1.0, (step - 48) / 432)
    return 0.0004 + 0.0005 * (1 + math.cos(math.pi * progress))

def validation_interval(step, val_acc):
    if step < 128 or val_acc >= 0.485:
        return 1
    if val_acc >= 0.47:
        return 2
    if val_acc >= 0.44:
        return 4
    return 8

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(128), labels.split(128)):
            height, width = x.shape[-2:]
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            logits = torch.zeros((y.numel(), 10), device=x.device)
            for dy in (-1, 0, 1):
                crops = [
                    padded[:, :, 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
                    for dx in (-1, 0, 1)
                ]
                views = torch.cat(crops + [crop.flip((3,)) for crop in crops])
                predictions = model(views).float().reshape(6, y.numel(), 10)
                logits += predictions.sum(dim=0)
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def main():
    deadline = monotonic() + 270
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)

    class_indices = [(train_labels == c).nonzero().flatten() for c in range(10)]

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.0032,
        betas=(0.85, 0.95),
        weight_decay=0.01,
    )
    steps = 0
    val_acc = 0.0
    last_validation = 0
    next_validation = 24

    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            if monotonic() >= deadline:
                break

            images = train_images.index_select(0, indices)
            labels = train_labels.index_select(0, indices)
            if steps == 0:
                model.initialize_stem(images)

            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, auxiliary_logits = model(augment(images), return_auxiliary=True)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.03)
                loss += 0.25 * F.cross_entropy(
                    auxiliary_logits, labels, label_smoothing=0.03
                )
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation:
                val_acc = accuracy(model, val_images, val_labels, use_amp)
                last_validation = steps
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    break
                next_validation = steps + validation_interval(steps, val_acc)
        if val_acc >= TARGET or monotonic() >= deadline:
            break

    if steps != last_validation or last_validation == 0:
        val_acc = accuracy(model, val_images, val_labels, use_amp)
    reached = steps if val_acc >= TARGET else None
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()