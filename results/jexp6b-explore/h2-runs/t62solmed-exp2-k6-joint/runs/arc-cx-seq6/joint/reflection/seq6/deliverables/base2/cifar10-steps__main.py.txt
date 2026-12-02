"""Train once on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math
from copy import deepcopy
from time import monotonic

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET = 0.50
FAILURE_SCORE = 10**9
TRAINING_TIME_LIMIT = 270

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    pixels = torch.from_numpy(full.data).index_select(0, indices)
    images = pixels.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    images.mul_(1.0 / 63.75).sub_(2.0)
    labels = torch.tensor(full.targets).index_select(0, indices).to(device)
    return images, labels

def augment(images, offsets):
    batch = images.shape[0]
    device = images.device
    shifts = torch.randint(-2, 3, (2, batch, 1), device=device)
    flip = torch.rand(batch, 1, device=device) < 0.5
    rows = (offsets + shifts[0]).clamp(0, 31)
    cols = torch.where(flip, 31 - offsets, offsets)
    cols = (cols + shifts[1]).clamp(0, 31)
    indices = torch.arange(batch, device=device)[:, None, None]
    cropped = images.permute(0, 2, 3, 1)[indices, rows[:, :, None], cols[:, None, :]]
    return cropped.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

@torch.no_grad()
def update_average(average, model, step):
    weight = max(0.35, 1.0 / step)
    torch._foreach_lerp_(tuple(average.parameters()), tuple(model.parameters()), weight)

def training_order(labels, balanced):
    order = torch.randperm(labels.numel(), device=labels.device)
    if not balanced:
        return order

    # Interleave the shuffled class queues while retaining every image.
    shuffled_labels = labels[order]
    membership = F.one_hot(shuffled_labels, num_classes=10)
    ranks = membership.cumsum(dim=0).gather(1, shuffled_labels[:, None]).squeeze(1)
    return order[ranks.argsort(stable=True)]

def main():
    deadline = monotonic() + TRAINING_TIME_LIMIT
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.99), weight_decay=0.02
    )
    average = deepcopy(model).requires_grad_(False)
    offsets = torch.arange(32, device=device)
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    step = 0
    next_validation = 16
    score = FAILURE_SCORE
    val_acc = 0.0
    time_limit_reached = False

    for epoch in range(EPOCHS):
        order = training_order(train_labels, balanced=(epoch == 0))
        for indices in order.split(BATCH_SIZE):
            step += 1
            if step <= 8:
                lr = 0.003 * step / 8
            elif step <= 24:
                lr = 0.003
            elif step <= 88:
                progress = (step - 24) / 64
                lr = 0.0012 + 0.0018 * (1.0 + math.cos(math.pi * progress)) / 2
            else:
                progress = (step - 88) / (total_steps - 88)
                lr = 0.0002 + 0.001 * (1.0 - progress)
            optimizer.param_groups[0]["lr"] = lr

            x = augment(train_images[indices], offsets)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_labels[indices])
            loss.backward()
            optimizer.step()
            update_average(average, model, step)

            time_limit_reached = monotonic() >= deadline
            if step == next_validation or step == total_steps or time_limit_reached:
                for averaged_buffer, buffer in zip(average.buffers(), model.buffers()):
                    averaged_buffer.copy_(buffer)
                val_acc = accuracy(average, val_images, val_labels, use_amp)
                print(f"step {step} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    score = step
                    break
                if time_limit_reached:
                    break
                if step < 32:
                    next_validation = step + 8
                elif step < 112:
                    next_validation = step + 1
                else:
                    next_validation = step + 4

        if score != FAILURE_SCORE or time_limit_reached:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()