"""Train once on the fixed CIFAR-10 subset and report the threshold step."""

import json
import math

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 9
SHIFT = 2

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device=device, dtype=torch.float32)
    images.mul_(4.0 / 255.0).sub_(2.0)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images, labels

def augment(images, indices, pixels):
    device = images.device
    count = indices.numel()
    offsets = torch.randint(2 * SHIFT + 1, (2, count, 1), device=device)
    flip = torch.rand((count, 1), device=device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    batch = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return batch.permute(0, 3, 1, 2)

def interleaved_order(labels, class_starts):
    """Shuffle within classes and interleave their examples without replacement."""
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    classes = labels[grouped]
    ranks = torch.arange(labels.numel(), device=labels.device) - class_starts[classes]
    # Rotate the class order each round so batch boundaries vary by class.
    keys = 10 * ranks + (classes - ranks).remainder(10)
    return grouped[keys.argsort()]

@torch.inference_mode()
def accuracy(model, images, flipped_images, labels, mixed_precision):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        for x, flipped, y in zip(
            images.split(512), flipped_images.split(512), labels.split(512)
        ):
            logits = model(x).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate(step):
    peak = 0.0032
    if step <= 8:
        return peak * (0.2 + 0.8 * step / 8)
    if step <= 78:
        progress = max(step - 20, 0) / 58
        return 0.0013 + (peak - 0.0013) * (1 + math.cos(math.pi * progress)) / 2
    progress = min((step - 78) / 242, 1.0)
    return 0.0005 + 0.0004 * (1 + math.cos(math.pi * progress))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    flipped_val_images = val_images.flip(2).permute(0, 3, 1, 2)
    val_images = val_images.permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images[:512].permute(0, 3, 1, 2))
    averaged_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.75))
    averaged_model.requires_grad_(False)
    averaged_model.train(False)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (SHIFT,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    steps, reached, val_acc = 0, None, 0.0
    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    class_counts = torch.bincount(train_labels, minlength=10)
    class_starts = class_counts.cumsum(0) - class_counts
    for _ in range(EPOCHS):
        order = interleaved_order(train_labels, class_starts)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_images, indices, pixels)
            y = train_labels[indices]
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            averaged_model.update_parameters(model)
            steps += 1

            should_validate = 12 <= steps <= 140 or (steps > 140 and steps % 10 == 0)
            if should_validate or steps == EPOCHS * steps_per_epoch:
                val_acc = accuracy(
                    averaged_model, val_images, flipped_val_images, val_labels, mixed_precision
                )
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