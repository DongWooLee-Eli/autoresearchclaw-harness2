"""Measure optimizer steps to 50% validation accuracy on the fixed CIFAR-10 split."""

import json
import math
import time

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def split_tensors(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device=device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).mul_(2 / 255).sub_(1)
    targets = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, targets

@torch.inference_mode()
def accuracy(model, images, targets, use_cuda):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_cuda):
        for x, y in zip(images.split(512), targets.split(512)):
            correct += (model(x).argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / targets.numel()

def main():
    deadline = time.monotonic() + 270
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = split_tensors(full, train, device)
    val_images, val_targets = split_tensors(full, val, device)
    model = CNN(train_images).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0035, betas=(0.75, 0.95), fused=use_cuda
    )

    steps = 0
    reached = None
    val_acc = 0.0
    next_validation = 4
    timed_out = False
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(train), device=device).split(BATCH_SIZE):
            x = train_images[indices].contiguous(memory_format=torch.channels_last)
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x)
            y = train_targets[indices]
            steps += 1
            warmup = min(steps / 4, 1.0)
            decay = min(max(steps - 16, 0) / 48, 1.0)
            lr = 0.0012 + 0.00115 * (1 + math.cos(math.pi * decay))
            opt.param_groups[0]["lr"] = warmup * lr

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()

            if steps >= next_validation or steps == total_steps or time.monotonic() >= deadline:
                val_acc = accuracy(model, val_images, val_targets, use_cuda)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}", flush=True)
                if val_acc >= 0.50:
                    reached = steps
                    break
                next_validation = steps + (1 if steps >= 24 or val_acc >= 0.48 else 4)
                timed_out = time.monotonic() >= deadline
                if timed_out:
                    break
        if reached is not None or timed_out:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()