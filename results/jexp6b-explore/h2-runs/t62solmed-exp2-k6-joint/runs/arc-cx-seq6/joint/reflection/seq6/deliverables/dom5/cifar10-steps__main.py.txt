"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET = 0.50

def subset_tensors(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device, torch.float32)
    labels = torch.tensor([dataset.targets[i] for i in subset.indices], device=device)
    return images.mul_(2.0 / 255.0).sub_(1.0).permute(0, 3, 1, 2), labels

def augment(padded, indices, pixels, radius):
    size = indices.numel()
    offsets = torch.randint(-radius, radius + 1, (2, size, 1), device=indices.device) + 2
    flip = torch.rand((size, 1), device=indices.device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return images.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, padded, labels):
    model.train(False)
    correct = torch.zeros((), dtype=torch.int64, device=padded.device)
    views = ((1, 1, 2.0), (0, 0, 1.0), (2, 2, 1.0))
    with torch.autocast(padded.device.type, dtype=torch.bfloat16, enabled=padded.is_cuda):
        for images, y in zip(padded.split(256), labels.split(256)):
            logits = torch.zeros((len(y), 10), device=padded.device)
            for row, col, weight in views:
                x = images[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits.add_(model(x).float() + model(x.flip(-1)).float(), alpha=weight)
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step):
    if step <= 12:
        return 0.0006 + (0.002 - 0.0006) * (step - 1) / 11
    progress = min((step - 12) / 400, 1.0)
    return 0.0003 + 0.0017 * (1.0 + math.cos(math.pi * progress)) / 2

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Running this experiment requires torchvision with CIFAR10 support.") from error

    deadline = time.monotonic() + 270
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    val_padded = F.pad(val_x, (1, 1, 1, 1), mode="reflect")

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    padded = F.pad(train_x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    opt = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=learning_rate(1), fused=device.type == "cuda",
    )

    step = 0
    val_acc = 0.0
    next_check = 16
    last_check = 0
    for epoch in range(EPOCHS):
        radius = 1 if epoch == 0 else 2
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(augment(padded, indices, pixels, radius))
                loss = F.cross_entropy(logits, train_y[indices])
            loss.backward()
            opt.param_groups[0]["lr"] = learning_rate(step + 1)
            opt.step()
            step += 1
            if step == next_check:
                val_acc = accuracy(model, val_padded, val_y)
                last_check = step
                print(f"step {step} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    break
                if 36 <= step < 80:
                    next_check = step + 1
                else:
                    next_check = step + (4 if val_acc >= 0.43 or step < 36 else 8)
            if time.monotonic() >= deadline:
                break
        if val_acc >= TARGET or time.monotonic() >= deadline:
            break

    if last_check != step:
        val_acc = accuracy(model, val_padded, val_y)
    reached = step if val_acc >= TARGET else None
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()