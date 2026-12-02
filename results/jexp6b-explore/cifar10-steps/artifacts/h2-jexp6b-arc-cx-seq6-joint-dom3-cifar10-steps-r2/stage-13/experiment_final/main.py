"""Measure optimizer steps to 50% validation accuracy on CIFAR-10."""
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TARGET = 0.50
FAILURE_SCORE = 10**9

def subset_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    images = images.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    images.mul_(4.0 / 255.0).sub_(2.0)
    labels = torch.tensor(dataset.targets, dtype=torch.long).index_select(0, indices)
    return images, labels.to(device)

@torch.no_grad()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.int64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def lr_factor(step, total_steps):
    if step <= 8:
        return 0.4 + 0.6 * step / 8
    if step <= 100:
        return 1.0
    progress = (step - 100) / (total_steps - 100)
    return 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2

def stratified_order(labels, counts, starts):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    classes = labels[grouped]
    ranks = torch.arange(labels.numel(), device=labels.device) - starts[classes]
    phase = torch.rand(counts.numel(), device=labels.device)
    # Interleave class queues in proportion to their training-set counts.
    positions = (ranks + phase[classes]) / counts[classes]
    return grouped[positions.argsort()]

def main():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    mixed_precision = use_cuda and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 0.002},
            {"params": model.classifier.parameters(), "lr": 0.004},
        ],
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=use_cuda,
    )
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps = 0
    val_acc = 0.0
    score = FAILURE_SCORE

    counts = torch.bincount(train_y, minlength=10)
    starts = counts.cumsum(dim=0) - counts
    for _ in range(EPOCHS):
        batches = stratified_order(train_y, counts, starts).split(BATCH_SIZE)
        for indices in batches:
            x = train_x.index_select(0, indices).contiguous(
                memory_format=torch.channels_last
            )
            y = train_y.index_select(0, indices)
            flip = torch.rand((x.shape[0], 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x)

            factor = lr_factor(steps + 1, total_steps)
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * factor

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            if 40 <= steps <= 70 or steps % 5 == 0 or steps == total_steps:
                val_acc = accuracy(model, val_x, val_y, mixed_precision)
                print(f"step {steps} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    score = steps
                    break
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()