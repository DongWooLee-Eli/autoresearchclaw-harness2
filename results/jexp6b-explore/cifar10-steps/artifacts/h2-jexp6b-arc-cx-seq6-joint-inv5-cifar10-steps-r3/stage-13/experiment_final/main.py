"""Measure optimizer steps to 50% validation accuracy on CIFAR-10."""
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN, whitening_filters

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
SHIFT = 2

def load_subset(full, subset, device):
    images = torch.as_tensor(full.data[subset.indices], device=device)
    images = images.float().sub_(127.5).div_(64).permute(0, 3, 1, 2)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    return images, labels

def augment(padded, indices, pixels):
    size = len(indices)
    offsets = torch.randint(2 * SHIFT + 1, (2, size, 1), device=padded.device)
    flip = torch.rand((size, 1), device=padded.device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return images.permute(0, 3, 1, 2)

@torch.no_grad()
def accuracy(model, padded_images, labels):
    model.eval()
    correct = torch.zeros((), device=labels.device, dtype=torch.long)
    # Give the unshifted image half the weight and average over pooling phases.
    crops = ((1, 1, 4), (0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1))
    with torch.autocast(labels.device.type, dtype=torch.float16, enabled=labels.is_cuda):
        for batch, targets in zip(padded_images.split(512), labels.split(512)):
            logits = torch.zeros((len(batch), 10), device=labels.device, dtype=torch.float32)
            for top, left, weight in crops:
                view = batch[:, :, top:top + 32, left:left + 32]
                logits += weight * model(view).float()
                logits += weight * model(view.flip((3,))).float()
            correct += (logits.argmax(dim=1) == targets).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step):
    if step <= 8:
        return 0.003 * step / 8
    progress = min(max(step - 20, 0) / 26, 1.0)
    return 0.001 + 0.001 * (1.0 + math.cos(math.pi * progress))

def stratified_order(labels, counts):
    """Shuffle within classes and spread each class across the epoch."""
    order = torch.randperm(len(labels), device=labels.device)
    grouped = order[labels[order].argsort(stable=True)]
    classes = labels[grouped]
    starts = counts.cumsum(0) - counts
    ranks = torch.arange(len(labels), device=labels.device) - starts[classes]
    phases = torch.rand(len(counts), device=labels.device)
    positions = (ranks + phases[classes]) / counts[classes]
    return grouped[positions.argsort()]

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    class_counts = torch.bincount(train_labels, minlength=10)
    val_images, val_labels = load_subset(full, val, device)
    val_images = F.pad(val_images, (1,) * 4, mode="reflect")
    filters, bias = whitening_filters(train_images)
    padded = F.pad(train_images, (SHIFT,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN(filters, bias).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.02, fused=device.type == "cuda"
    )
    steps = 0
    score = 10**9
    next_check = 25
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    for _ in range(EPOCHS):
        order = stratified_order(train_labels, class_counts)
        # Distribute the remainder so BatchNorm never gets an 8-image batch.
        for indices in order.tensor_split(steps_per_epoch):
            images = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                targets = train_labels[indices]
                logits, spatial_logits, shallow_logits = model(images, return_aux=True)
                loss = F.cross_entropy(logits, targets) + 0.2 * (
                    F.cross_entropy(spatial_logits, targets)
                    + F.cross_entropy(shallow_logits, targets)
                )
            loss.backward()
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.step()
            steps += 1

            if steps == next_check or steps == total_steps:
                val_acc = accuracy(model, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                if steps >= 120:
                    next_check = steps + 10
                elif val_acc >= 0.46:
                    next_check = steps + 1
                elif val_acc >= 0.42:
                    next_check = steps + 2
                else:
                    next_check = steps + 5
        if score == steps:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()