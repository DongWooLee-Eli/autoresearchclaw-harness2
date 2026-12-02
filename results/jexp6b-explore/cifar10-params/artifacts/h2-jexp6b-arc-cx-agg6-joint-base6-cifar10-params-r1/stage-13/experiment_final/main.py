"""Train and score a compact CIFAR-10 classifier."""
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.004
FINAL_LR = 0.0003
CROP_PADDING = 3

def augment(images, pixels):
    batch_size = images.size(0)
    device = images.device
    padded = F.pad(images, (CROP_PADDING,) * 4, mode="reflect")
    offsets = torch.randint(
        0, 2 * CROP_PADDING + 1, (2, batch_size, 1, 1), device=device
    )
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = pixels.view(1, 32, 1) + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    batch = torch.arange(batch_size, device=device).view(-1, 1, 1)
    return padded[batch, :, rows, cols].permute(0, 3, 1, 2)

def load_subset(subset, device):
    indices = subset.indices
    images = torch.from_numpy(subset.dataset.data[indices]).to(device)
    images = images.float().mul_(4.0 / 255.0).sub_(2.0)
    targets = torch.tensor(subset.dataset.targets, dtype=torch.long)[indices]
    return images.permute(0, 3, 1, 2), targets.to(device)

@torch.inference_mode()
def accuracy(model, images, targets):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), targets.split(256)):
        width = x.size(-1)
        padded = F.pad(x, (2, 2, 0, 0), mode="reflect")
        logits = model(x) + model(x.flip((-1,)))
        for start in (0, 4):
            shifted = padded[..., start:start + width]
            logits += model(shifted) + model(shifted.flip((-1,)))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = load_subset(train, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    pixels = torch.arange(32, device=device)

    steps_per_epoch = math.ceil(len(train_targets) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_targets), device=device)
        loss_sum = torch.zeros((), device=device)

        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                lr = PEAK_LR * (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr = FINAL_LR + (PEAK_LR - FINAL_LR) * (
                    0.5 + 0.5 * math.cos(math.pi * progress)
                )
            optimizer.param_groups[0]["lr"] = lr

            x = augment(train_images[indices], pixels)
            y = train_targets[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * indices.numel()
            step += 1

        mean_loss = loss_sum.item() / len(train_targets)
        print(f"epoch {epoch} train_loss {mean_loss:.4f}")

    del optimizer
    model.fuse_for_inference()
    val_images, val_targets = load_subset(val, device)
    val_acc = accuracy(model, val_images, val_targets)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()