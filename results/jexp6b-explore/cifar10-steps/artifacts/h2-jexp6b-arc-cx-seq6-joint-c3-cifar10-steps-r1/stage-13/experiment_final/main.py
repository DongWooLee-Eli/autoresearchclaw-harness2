"""Measure the first optimizer step with at least 50% CIFAR-10 validation accuracy."""

import json
import math
import time

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
SHIFT = 2

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded, indices, coordinates):
    count = len(indices)
    offsets = torch.randint(2 * SHIFT + 1, (2, count, 1), device=padded.device)
    flip = torch.rand(count, 1, device=padded.device) < 0.5
    rows = coordinates + offsets[0]
    cols = torch.where(flip, 31 - coordinates, coordinates) + offsets[1]
    return padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]].permute(
        0, 3, 1, 2
    )

def stratified_order(class_indices):
    """Shuffle within classes and interleave the queues without replacement."""
    device = class_indices[0].device
    class_slots = torch.randperm(len(class_indices), device=device)
    shuffled = []
    priorities = []
    for slot, indices in zip(class_slots, class_indices):
        ranks = torch.randperm(len(indices), device=device)
        shuffled.append(indices[ranks])
        priorities.append(torch.arange(len(indices), device=device) * len(class_indices) + slot)
    return torch.cat(shuffled)[torch.cat(priorities).argsort()]

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = labels.new_zeros(())
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step):
    if step <= 6:
        return 0.003 * (0.2 + 0.8 * step / 6)
    progress = min(1.0, max(0.0, (step - 45) / 170))
    return 0.00035 + 0.00265 * (1 + math.cos(math.pi * progress)) / 2

def main():
    start = time.monotonic()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images, (SHIFT,) * 4, mode="reflect").permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    class_indices = [(train_labels == label).nonzero(as_tuple=True)[0] for label in range(10)]
    steps = 0
    val_acc = 0.0
    score = 10**9
    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            opt.param_groups[0]["lr"] = learning_rate(steps + 1)
            opt.zero_grad(set_to_none=True)
            x = augment(padded, indices, coordinates)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), train_labels[indices])
            loss.backward()
            opt.step()
            steps += 1

            if steps >= 14:
                val_acc = accuracy(model, val_images, val_labels, mixed_precision)
                if val_acc >= 0.50:
                    score = steps
                    break
                if time.monotonic() - start >= 260:
                    break
        if score < 10**9 or time.monotonic() - start >= 260:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()