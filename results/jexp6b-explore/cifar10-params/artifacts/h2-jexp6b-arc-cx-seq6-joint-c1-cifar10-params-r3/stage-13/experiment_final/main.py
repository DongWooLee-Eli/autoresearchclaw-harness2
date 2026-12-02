"""Train once and score the fused inference model on the fixed CIFAR-10 split."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 20
PADDING = 3
PEAK_LR = 0.004
FINAL_LR = 0.0003
WARMUP_STEPS = 75

def prepare_subset(full, indices, device):
    images = torch.from_numpy(full.data[indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    labels = torch.tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images, labels

def augment(padded, indices, pixels):
    size = indices.numel()
    offsets = torch.randint(
        2 * PADDING + 1, (2, size, 1, 1), device=indices.device
    )
    flip = torch.rand((size, 1, 1), device=indices.device) < 0.5
    rows = pixels.view(1, 32, 1) + offsets[0]
    columns = pixels.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + offsets[1]
    images = padded[indices.view(-1, 1, 1), rows, columns]
    return images.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for batch, targets in zip(images.split(256), labels.split(256)):
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        logits = 2 * (model(batch) + model(batch.flip(dims=(3,))))
        for row, column in ((0, 2), (4, 2), (2, 0), (2, 4)):
            crop = padded[:, :, row:row + 32, column:column + 32]
            logits += model(crop) + model(crop.flip(dims=(3,)))
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = prepare_subset(full, train.indices, device)
    val_images, val_labels = prepare_subset(full, val.indices, device)
    del train, val, unused, full

    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_images
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(train_labels.numel(), device=device)
        train_loss = torch.zeros((), device=device)
        for indices in permutation.split(BATCH_SIZE):
            if step < WARMUP_STEPS:
                lr = PEAK_LR * (0.2 + 0.8 * (step + 1) / WARMUP_STEPS)
            else:
                progress = (step - WARMUP_STEPS) / (total_steps - WARMUP_STEPS - 1)
                cosine = (1 + math.cos(math.pi * progress)) / 2
                lr = FINAL_LR + (PEAK_LR - FINAL_LR) * cosine
            optimizer.param_groups[0]["lr"] = lr

            images = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                model(images), train_labels[indices], label_smoothing=0.03
            )
            loss.backward()
            optimizer.step()
            train_loss += loss.detach()
            step += 1

        print(f"epoch {epoch} train_loss {train_loss.item() / steps_per_epoch:.4f}")

    del optimizer
    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()